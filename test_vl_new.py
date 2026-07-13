#!/usr/bin/env python3
"""Fast local PaddleOCR-VL 1.6 console runner.

The script tunes CPU/OpenMP/Paddle environment variables before importing heavy
native libraries, detects the best local inference device, renders PDF pages to
NumPy arrays, runs PaddleOCR-VL, and writes compact JSON + Markdown outputs.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing
import os
import platform
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

DISCARD_CLASSES = {"figure", "equation", "seal", "sign", "header", "footer", "page_number", "footnote"}
IMAGE_SUFFIXES = {".bmp", ".dib", ".jpeg", ".jpg", ".jpe", ".jp2", ".png", ".webp", ".pbm", ".pgm", ".ppm", ".pxm", ".pnm", ".tif", ".tiff"}


@dataclass(frozen=True)
class RuntimeConfig:
    cpu_threads: int
    device: str | None
    engine: str | None
    batch_size: int
    dpi: int
    paddle_home: Path
    paddlex_home: Path


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fast local PaddleOCR-VL 1.6 document recognition")
    parser.add_argument("input", nargs="?", default=None, help="PDF or image path. Defaults to test.pdf, or the only PDF in the directory.")
    parser.add_argument("--output-dir", default="output_results", help="Directory for recognized_layout.json and recognized_text.md")
    parser.add_argument("--pipeline-version", default="v1.6", help="PaddleOCR-VL pipeline version")
    parser.add_argument("--engine", choices=("auto", "paddle", "paddle_static", "paddle_dynamic", "transformers"), default="auto", help="Use PaddleOCR default engine for speed unless transformers is explicitly required")
    parser.add_argument("--device", default="auto", help="auto, cpu, gpu, gpu:0, xpu, dcu, etc. auto lets PaddleOCR prefer GPU and fall back to CPU")
    parser.add_argument("--threads", type=positive_int, default=0, help="PaddleOCR CPU inference threads. Default: all logical CPUs")
    parser.add_argument("--omp-threads", type=positive_int, default=1, help="OpenMP/BLAS threads. Default: 1 to avoid Paddle data-parallel oversubscription")
    parser.add_argument("--enable-hpi", action="store_true", help="Enable PaddleOCR high-performance inference mode")
    parser.add_argument("--disable-mkldnn", action="store_true", help="Disable MKL-DNN CPU acceleration; enabled by default")
    parser.add_argument("--mkldnn-cache-capacity", type=positive_int, default=32, help="MKL-DNN cache capacity for CPU inference. Default: 32")
    parser.add_argument("--use-queues", action=argparse.BooleanOptionalAction, default=True, help="Use PaddleOCR internal queues for asynchronous PDF/layout/VLM stages")
    parser.add_argument("--render-mode", choices=("ram", "paddle"), default="ram", help="PDF/image input mode: pre-render to RAM or pass the path directly to PaddleOCR")
    parser.add_argument("--stream", action="store_true", help="Use predict_iter() when available to stream results")
    parser.add_argument("--min-pixels", type=positive_int, default=0, help="Minimum input pixels for the VL model; 0 keeps PaddleOCR default")
    parser.add_argument("--max-pixels", type=positive_int, default=0, help="Maximum input pixels for the VL model; lower values can speed up CPU inference")
    parser.add_argument("--batch-size", type=positive_int, default=0, help="Prediction batch size. Default: GPU=8, CPU=min(4,pages)")
    parser.add_argument("--dpi", type=positive_int, default=150, help="PDF render DPI. Lower is faster; 150 is a good speed/quality default")
    parser.add_argument("--cache-dir", default=None, help="Paddle cache directory. Default: ./paddle_cache, or C:/Temp/.paddle on Windows")
    parser.add_argument("--no-layout", action="store_true", help="Disable layout detection when only raw recognition is needed")
    parser.add_argument("--doc-preprocess", action="store_true", help="Enable orientation classification and unwarping; slower but may help poor scans")
    parser.add_argument("--vl-rec-backend", default=None, help="Optional accelerated VLM server backend, e.g. vllm-server")
    parser.add_argument("--vl-rec-server-url", default=None, help="Optional accelerated VLM server URL, e.g. http://localhost:8118/v1")
    parser.add_argument("--vl-rec-max-concurrency", type=positive_int, default=0, help="Concurrent VLM server requests when --vl-rec-backend is used")
    return parser


def default_input_path() -> Path:
    test_pdf = Path("test.pdf")
    if test_pdf.exists():
        return test_pdf
    pdfs = sorted(Path.cwd().glob("*.pdf"))
    if len(pdfs) == 1:
        return pdfs[0]
    return test_pdf


def detect_nvidia_gpu() -> bool:
    if shutil.which("nvidia-smi") is None:
        return False
    result = subprocess.run(["nvidia-smi", "-L"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    return result.returncode == 0


def choose_cache_dirs(raw: str | None) -> tuple[Path, Path]:
    if raw:
        paddle_home = Path(raw).expanduser().resolve()
        return paddle_home, paddle_home / "paddlex"
    if platform.system().lower() == "windows":
        # Keep model caches outside user profiles to avoid Unicode/Cyrillic path
        # issues in Paddle/PaddleX native dependencies on Windows.
        return Path("C:/Temp/.paddle"), Path("C:/Temp/.paddlex")
    paddle_home = (Path.cwd() / "paddle_cache").resolve()
    return paddle_home, paddle_home / "paddlex"


def tune_environment(args: argparse.Namespace) -> RuntimeConfig:
    cpu_threads = args.threads or max(1, multiprocessing.cpu_count())
    paddle_home, paddlex_home = choose_cache_dirs(args.cache_dir)
    paddle_home.mkdir(parents=True, exist_ok=True)
    paddlex_home.mkdir(parents=True, exist_ok=True)

    os.environ["PADDLE_HOME"] = str(paddle_home)
    os.environ["PADDLE_PDX_HOME"] = str(paddlex_home)
    if platform.system().lower() == "windows" and args.cache_dir is None:
        # PaddleX versions used by PaddleOCR-VL may still resolve official_models
        # under Path.home() instead of PADDLE_PDX_HOME. Point home-related
        # variables at C:/Temp before importing paddleocr to avoid Cyrillic paths.
        os.environ["HOME"] = "C:/Temp"
        os.environ["USERPROFILE"] = "C:/Temp"
        os.environ["HOMEDRIVE"] = "C:"
        os.environ["HOMEPATH"] = "/Temp"
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    os.environ.setdefault("PADDLE_DISABLE_WARNINGS", "1")
    os.environ["CPU_NUM_THREADS"] = str(cpu_threads)
    os.environ["OMP_NUM_THREADS"] = str(args.omp_threads)
    os.environ.setdefault("MKL_NUM_THREADS", str(args.omp_threads))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(args.omp_threads))
    os.environ.setdefault("NUMEXPR_NUM_THREADS", str(args.omp_threads))
    os.environ.setdefault("FLAGS_allocator_strategy", "auto_growth")

    device = None if args.device == "auto" else args.device
    gpu_available = detect_nvidia_gpu()
    engine = None if args.engine in ("auto", "paddle") else args.engine
    default_batch = 8 if gpu_available or (device and device.startswith("gpu")) else 4
    batch_size = args.batch_size or default_batch
    return RuntimeConfig(cpu_threads=cpu_threads, device=device, engine=engine, batch_size=batch_size, dpi=args.dpi, paddle_home=paddle_home, paddlex_home=paddlex_home)


def configure_cv2_threads(cpu_threads: int) -> None:
    import cv2

    cv2.setNumThreads(cpu_threads)
    cv2.ocl.setUseOpenCL(True)


def load_inputs(input_path: Path, dpi: int) -> list[Any]:
    import cv2
    import numpy as np

    if input_path.suffix.lower() == ".pdf":
        if importlib.util.find_spec("fitz") is None:
            raise RuntimeError("PyMuPDF is required for PDF input: python -m pip install pymupdf")
        import fitz

        images: list[Any] = []
        with fitz.open(input_path) as pdf_doc:
            print(f"PDF detected: {pdf_doc.page_count} page(s); rendering at {dpi} DPI...")
            for page_idx in range(pdf_doc.page_count):
                pix = pdf_doc.load_page(page_idx).get_pixmap(dpi=dpi, alpha=False)
                img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
                if pix.n == 3:
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                elif pix.n == 1:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                images.append(img)
        return images

    if input_path.suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError(f"Unsupported input type: {input_path.suffix}")
    img = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read image: {input_path}")
    return [img]


def create_pipeline(args: argparse.Namespace, cfg: RuntimeConfig) -> Any:
    from paddleocr import PaddleOCRVL

    kwargs: dict[str, Any] = {
        "pipeline_version": args.pipeline_version,
        "use_doc_orientation_classify": bool(args.doc_preprocess),
        "use_doc_unwarping": bool(args.doc_preprocess),
        "use_layout_detection": not bool(args.no_layout),
        "enable_hpi": bool(args.enable_hpi),
        "enable_mkldnn": not bool(args.disable_mkldnn),
        "mkldnn_cache_capacity": args.mkldnn_cache_capacity,
        "cpu_threads": cfg.cpu_threads,
        "use_queues": bool(args.use_queues),
    }
    if args.min_pixels:
        kwargs["min_pixels"] = args.min_pixels
    if args.max_pixels:
        kwargs["max_pixels"] = args.max_pixels
    if cfg.device is not None:
        kwargs["device"] = cfg.device
    if cfg.engine is not None:
        kwargs["engine"] = cfg.engine
    if args.vl_rec_backend:
        kwargs["vl_rec_backend"] = args.vl_rec_backend
    if args.vl_rec_server_url:
        kwargs["vl_rec_server_url"] = args.vl_rec_server_url
    if args.vl_rec_max_concurrency:
        kwargs["vl_rec_max_concurrency"] = args.vl_rec_max_concurrency
    return PaddleOCRVL(**kwargs)


def extract_result_json(res: Any) -> dict[str, Any]:
    if hasattr(res, "json") and isinstance(res.json, dict):
        return res.json.get("res", {})
    if isinstance(res, dict):
        return res.get("res", res)
    return {}


def extract_markdown(res: Any) -> str:
    if hasattr(res, "markdown") and isinstance(res.markdown, dict):
        return str(res.markdown.get("markdown_texts") or res.markdown.get("text") or "")
    if hasattr(res, "html") and res.html:
        html = res.html.get("html", res.html) if isinstance(res.html, dict) else res.html
        return str(html)
    return ""


def collect_outputs(results: Iterable[Any]) -> tuple[dict[str, list[Any]], str]:
    layout_data: dict[str, list[Any]] = {}
    markdown_parts: list[str] = []
    for idx, res in enumerate(results, start=1):
        page_key = f"page_{idx}"
        layout_data[page_key] = []
        data = extract_result_json(res)
        boxes = data.get("layout_det_res", {}).get("boxes", [])
        for box in boxes:
            label = str(box.get("label", "")).lower()
            if label not in DISCARD_CLASSES and "coordinate" in box:
                layout_data[page_key].append(box["coordinate"])
        markdown_parts.append(f"<!-- START OF PAGE {idx} -->\n{extract_markdown(res)}")
    return layout_data, "\n\n".join(markdown_parts).strip()


def main() -> int:
    started = time.perf_counter()
    parser = build_parser()
    args = parser.parse_args()
    input_path = Path(args.input).expanduser() if args.input else default_input_path()
    input_path = input_path.resolve()
    if not input_path.exists():
        parser.error(f"input file not found: {input_path}")
    if args.min_pixels and args.max_pixels and args.min_pixels > args.max_pixels:
        parser.error("--min-pixels cannot be greater than --max-pixels")

    cfg = tune_environment(args)
    configure_cv2_threads(cfg.cpu_threads)
    print(
        f"Runtime: threads={cfg.cpu_threads}, omp_threads={args.omp_threads}, device={cfg.device or 'auto'}, "
        f"engine={cfg.engine or 'paddle-default'}, batch={cfg.batch_size}, "
        f"hpi={args.enable_hpi}, mkldnn={not args.disable_mkldnn}, "
        f"mkldnn_cache={args.mkldnn_cache_capacity}, use_queues={args.use_queues}, "
        f"render_mode={args.render_mode}, stream={args.stream}, "
        f"paddle_home={cfg.paddle_home}, paddlex_home={cfg.paddlex_home}"
    )

    t0 = time.perf_counter()
    if args.render_mode == "ram":
        input_payload: Any = load_inputs(input_path, cfg.dpi)
        item_count = len(input_payload)
        print(f"Prepared {item_count} page/image array(s) in {time.perf_counter() - t0:.2f}s")
    else:
        input_payload = str(input_path)
        item_count = 1
        print(f"Using PaddleOCR direct path input in {time.perf_counter() - t0:.2f}s")

    t0 = time.perf_counter()
    pipeline = create_pipeline(args, cfg)
    print(f"PaddleOCR-VL pipeline loaded in {time.perf_counter() - t0:.2f}s")

    t0 = time.perf_counter()
    predict_kwargs = {"batch_size": min(cfg.batch_size, item_count) if args.render_mode == "ram" else cfg.batch_size}
    predict_fn = pipeline.predict_iter if args.stream and hasattr(pipeline, "predict_iter") else pipeline.predict
    try:
        output = predict_fn(input_payload, **predict_kwargs)
    except TypeError:
        output = predict_fn(input_payload)
    layout_data, markdown = collect_outputs(output)
    elapsed_infer = time.perf_counter() - t0
    processed_pages = max(1, len(layout_data))
    print(f"Inference complete in {elapsed_infer:.2f}s ({elapsed_infer / processed_pages:.2f}s/page)")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "recognized_layout.json"
    md_path = output_dir / "recognized_text.md"
    json_path.write_text(json.dumps(layout_data, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(markdown, encoding="utf-8")
    print(f"Layout JSON: {json_path.resolve()}")
    print(f"Markdown: {md_path.resolve()}")
    print(f"Total elapsed: {time.perf_counter() - started:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

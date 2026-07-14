#!/usr/bin/env python3
"""Direct PaddleOCR text extractor for PDF files and images.

This script uses the PaddleOCR 3.x ``PaddleOCR.predict()`` API. It is
intentionally simpler than the PaddleOCR-VL runner: it extracts recognized
text lines only and writes them to a UTF-8 text file. The file name is kept for
backward compatibility. For Russian OCR it keeps PP-OCRv6 as the pipeline
version and explicitly selects a Cyrillic text recognition model.
"""

from __future__ import annotations

import argparse
import logging
import os
import platform
import warnings
from pathlib import Path
from typing import Any

IMAGE_SUFFIXES = {".bmp", ".dib", ".jpeg", ".jpg", ".jpe", ".jp2", ".png", ".webp", ".pbm", ".pgm", ".ppm", ".pxm", ".pnm", ".tif", ".tiff"}


def configure_environment(cache_dir: Path | None) -> tuple[Path, Path]:
    """Set Paddle cache/warning flags before importing PaddleOCR."""
    if cache_dir is not None:
        paddle_home = cache_dir.expanduser().resolve()
        paddlex_home = paddle_home / "paddlex"
    elif platform.system().lower() == "windows":
        paddle_home = Path("C:/Temp/.paddle")
        paddlex_home = Path("C:/Temp/.paddlex")
        os.environ.setdefault("HOME", "C:/Temp")
        os.environ.setdefault("USERPROFILE", "C:/Temp")
        os.environ.setdefault("HOMEDRIVE", "C:")
        os.environ.setdefault("HOMEPATH", "/Temp")
    else:
        paddle_home = (Path.cwd() / "paddle_cache").resolve()
        paddlex_home = paddle_home / "paddlex"

    paddle_home.mkdir(parents=True, exist_ok=True)
    paddlex_home.mkdir(parents=True, exist_ok=True)
    os.environ["PADDLE_HOME"] = str(paddle_home)
    os.environ["PADDLE_PDX_HOME"] = str(paddlex_home)
    os.environ["PADDLE_PDX_CACHE_HOME"] = str(paddlex_home)
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    os.environ.setdefault("PADDLE_DISABLE_WARNINGS", "1")
    os.environ.setdefault("FLAGS_enable_pir_api", "0")
    os.environ.setdefault("FLAGS_minloglevel", "2")
    os.environ.setdefault("GLOG_minloglevel", "2")
    logging.getLogger("ppocr").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    return paddle_home, paddlex_home


class DirectPaddleOCRv6Processor:
    """Thin wrapper around PaddleOCR 3.x text recognition."""

    def __init__(
        self,
        device: str,
        lang: str,
        ocr_version: str,
        text_recognition_model_name: str | None,
        enable_doc_orientation: bool,
        enable_doc_unwarping: bool,
        enable_textline_orientation: bool,
    ) -> None:
        from paddleocr import PaddleOCR

        print(
            f"[...] Инициализация PaddleOCR "
            f"({device}, lang={lang}, ocr_version={ocr_version}, "
            f"text_recognition_model={text_recognition_model_name or 'auto'})..."
        )
        kwargs: dict[str, Any] = {
            "device": device,
            "ocr_version": ocr_version,
            "use_doc_orientation_classify": enable_doc_orientation,
            "use_doc_unwarping": enable_doc_unwarping,
            "use_textline_orientation": enable_textline_orientation,
        }
        if text_recognition_model_name:
            kwargs["text_recognition_model_name"] = text_recognition_model_name
        else:
            kwargs["lang"] = lang
        self.ocr_engine = PaddleOCR(**kwargs)

    def extract_text(self, img_bgr: Any) -> str:
        if img_bgr is None:
            return ""

        result = self.ocr_engine.predict(img_bgr)
        page_lines: list[str] = []
        for res in result:
            data = res.json if hasattr(res, "json") else res
            if isinstance(data, dict) and "res" in data:
                data = data["res"]
            if isinstance(data, dict):
                page_lines.extend(str(text) for text in data.get("rec_texts", []))
        return "\n".join(page_lines)


def render_pdf_pages(file_path: Path, dpi: int, zoom: float | None) -> list[Any]:
    import cv2
    import fitz
    import numpy as np

    pages: list[Any] = []
    with fitz.open(file_path) as doc:
        print(f"[...] Обработка PDF: {file_path}")
        for page_num in range(doc.page_count):
            print(f" -> Страница {page_num + 1} из {doc.page_count}...")
            if zoom is None:
                pix = doc.load_page(page_num).get_pixmap(dpi=dpi, alpha=False)
            else:
                pix = doc.load_page(page_num).get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
            img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
            if pix.n == 3:
                pages.append(cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR))
            elif pix.n == 1:
                pages.append(cv2.cvtColor(img_array, cv2.COLOR_GRAY2BGR))
            else:
                pages.append(cv2.cvtColor(img_array, cv2.COLOR_RGBA2BGR))
    return pages


def preprocess_image(img_bgr: Any, mode: str) -> Any:
    import cv2

    if mode == "none":
        return img_bgr
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if mode == "grayscale":
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if mode == "binarize":
        denoised = cv2.medianBlur(gray, 3)
        binary = cv2.adaptiveThreshold(
            denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11
        )
        return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    raise ValueError(f"Unsupported preprocess mode: {mode}")


def save_debug_image(img_bgr: Any, output_dir: Path, stem: str) -> None:
    import cv2

    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_dir / f"{stem}.png"), img_bgr)


def recognize_file(
    file_path: Path,
    processor: DirectPaddleOCRv6Processor,
    dpi: int,
    zoom: float | None,
    preprocess: str,
    debug_images_dir: Path | None,
) -> str:
    import cv2

    ext = file_path.suffix.lower()
    if ext == ".pdf":
        page_outputs = []
        for page_num, img_bgr in enumerate(render_pdf_pages(file_path, dpi, zoom), start=1):
            processed_img = preprocess_image(img_bgr, preprocess)
            if debug_images_dir is not None:
                save_debug_image(processed_img, debug_images_dir, f"page_{page_num:04d}")
            page_text = processor.extract_text(processed_img)
            page_outputs.append(f"--- СТРАНИЦА {page_num} ---\n{page_text}")
        return "\n\n".join(page_outputs)

    if ext in IMAGE_SUFFIXES:
        img = cv2.imread(str(file_path), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Не удалось прочитать изображение: {file_path}")
        processed_img = preprocess_image(img, preprocess)
        if debug_images_dir is not None:
            save_debug_image(processed_img, debug_images_dir, file_path.stem)
        return processor.extract_text(processed_img)

    raise ValueError(f"Неподдерживаемый формат файла: {ext}")


def default_text_recognition_model(lang: str, raw_model_name: str | None) -> str | None:
    if raw_model_name:
        return raw_model_name
    if lang.lower() in {"ru", "uk", "be", "bg", "sr", "mn", "cyrillic"}:
        return "cyrillic_PP-OCRv5_mobile_rec"
    return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Direct PaddleOCR text extraction for PDF files and images")
    parser.add_argument("input", nargs="?", default="test.pdf", help="PDF or image path. Default: test.pdf")
    parser.add_argument("--output", default="ocr_result.txt", help="UTF-8 text output path. Default: ocr_result.txt")
    parser.add_argument("--device", default="cpu", help="PaddleOCR device, e.g. cpu, gpu, gpu:0. Default: cpu")
    parser.add_argument("--lang", default="ru", help="Recognition language. Default: ru for Russian/Cyrillic documents")
    parser.add_argument("--ocr-version", default="PP-OCRv6", help="PaddleOCR pipeline/model family. Default: PP-OCRv6")
    parser.add_argument("--text-recognition-model-name", default=None, help="Explicit recognition model. Default for --lang ru: cyrillic_PP-OCRv5_mobile_rec")
    parser.add_argument("--cache-dir", default=None, help="Paddle cache directory. Default: C:/Temp on Windows, ./paddle_cache elsewhere")
    parser.add_argument("--pdf-dpi", type=int, default=300, help="PDF render DPI. Default: 300 for scanned Russian documents")
    parser.add_argument("--zoom", type=float, default=None, help="Optional PDF render zoom factor; overrides --pdf-dpi when set")
    parser.add_argument("--preprocess", choices=("none", "grayscale", "binarize"), default="grayscale", help="Image preprocessing before OCR. Default: grayscale")
    parser.add_argument("--enable-doc-orientation", action="store_true", help="Enable document orientation classification before OCR")
    parser.add_argument("--enable-doc-unwarping", action="store_true", help="Enable document unwarping before OCR")
    parser.add_argument("--enable-textline-orientation", action="store_true", help="Enable text line orientation classification before OCR")
    parser.add_argument("--debug-images-dir", default=None, help="Optional directory for rendered/preprocessed PNG images")
    parser.add_argument("--no-print-result", action="store_true", help="Do not print recognized text to stdout; only save --output")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    text_recognition_model_name = default_text_recognition_model(args.lang, args.text_recognition_model_name)
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.exists():
        parser.error(f"input file not found: {input_path}")
    if args.pdf_dpi <= 0:
        parser.error("--pdf-dpi must be greater than zero")
    if args.zoom is not None and args.zoom <= 0:
        parser.error("--zoom must be greater than zero")

    paddle_home, paddlex_home = configure_environment(Path(args.cache_dir) if args.cache_dir else None)
    print(f"Cache: PADDLE_HOME={paddle_home}, PADDLE_PDX_CACHE_HOME={paddlex_home}")

    processor = DirectPaddleOCRv6Processor(
        args.device,
        args.lang,
        args.ocr_version,
        text_recognition_model_name,
        args.enable_doc_orientation,
        args.enable_doc_unwarping,
        args.enable_textline_orientation,
    )
    debug_images_dir = Path(args.debug_images_dir) if args.debug_images_dir else None
    extracted_text = recognize_file(
        input_path, processor, args.pdf_dpi, args.zoom, args.preprocess, debug_images_dir
    )

    if not args.no_print_result:
        print(f"\n=== РЕЗУЛЬТАТ РАСПОЗНАВАНИЯ ({args.ocr_version}) ===")
        print(extracted_text)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(extracted_text, encoding="utf-8")
    print(f"\n[Успешно] Текст сохранен в файл: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

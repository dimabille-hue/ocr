# PaddleOCR-VL 1.6 console utility

`test_vl_new.py` is a console runner for local PaddleOCR-VL 1.6 recognition of PDF files and images. The script prepares Paddle/OpenMP CPU settings before importing native libraries, optionally uses GPU autodetection, renders PDF pages directly to RAM, runs `PaddleOCRVL`, and writes layout JSON plus recognized Markdown text.

## Requirements

Install the native/runtime dependencies that match your machine:

```bash
python -m pip install paddleocr pymupdf opencv-python numpy
```

For GPU acceleration, install the PaddlePaddle build that matches your CUDA version according to the official PaddlePaddle/PaddleOCR installation instructions. If `nvidia-smi` is available and works, the utility selects a larger default batch size.

## Basic usage

```bash
python test_vl_new.py path/to/document.pdf
```

If the input path is omitted, the utility looks for `test.pdf`; if it is absent and the current directory contains exactly one PDF, that PDF is used.

Output files are written to `output_results/` by default:

- `recognized_layout.json` — filtered layout block coordinates by page.
- `recognized_text.md` — recognized text/HTML/Markdown by page.

## Command-line options

| Option | Default | Description |
| --- | --- | --- |
| `input` | `test.pdf` or the only PDF in the current directory | PDF or image path to recognize. Supported image extensions include common BMP/JPEG/PNG/WebP/TIFF/PNM variants. |
| `--output-dir DIR` | `output_results` | Directory for `recognized_layout.json` and `recognized_text.md`. |
| `--pipeline-version VERSION` | `v1.6` | PaddleOCR-VL pipeline version passed to `PaddleOCRVL`. |
| `--engine {auto,paddle,transformers}` | `auto` | `auto` and `paddle` use the PaddleOCR default engine for speed. Use `transformers` only when that backend is explicitly required. |
| `--device DEVICE` | `auto` | In `auto` mode the device is not forced and PaddleOCR can choose the best available backend. You can set `cpu`, `gpu`, `gpu:0`, `xpu`, `dcu`, etc. |
| `--threads N` | all logical CPUs | Number of CPU threads used for OpenMP/Paddle/OpenCV-related CPU work. Sets `CPU_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, and `NUMEXPR_NUM_THREADS`. |
| `--batch-size N` | GPU: `8`; CPU: `4` | Batch size for `pipeline.predict`. The actual value is capped by the number of pages/images in the current input. |
| `--dpi N` | `150` | PDF render DPI. Lower values are faster and use less RAM; higher values may improve recognition quality for small text. |
| `--cache-dir DIR` | Linux/macOS: `./paddle_cache`; Windows: `C:/Temp/.paddle` | Paddle/PaddleX cache directory. Also sets `PADDLE_HOME` and `PADDLE_PDX_HOME`. |
| `--no-layout` | disabled | Disables layout detection when only raw recognition is needed. This can reduce work for simple documents. |
| `--doc-preprocess` | disabled | Enables document orientation classification and unwarping. This can improve poor scans but is slower, so it is off by default. |
| `--vl-rec-backend BACKEND` | unset | Optional accelerated VLM server backend, for example `vllm-server`, when using an external inference server. |
| `--vl-rec-server-url URL` | unset | URL for the accelerated VLM server, for example `http://localhost:8118/v1`. |
| `--vl-rec-max-concurrency N` | unset | Maximum concurrent VLM server requests when `--vl-rec-backend` is used. |
| `-h`, `--help` | — | Print the full CLI help. |

## Performance-oriented examples

### Fast local auto mode

```bash
python test_vl_new.py test5str.pdf
```

Use this first. It keeps the PaddleOCR default engine, does not force CPU/GPU manually, uses all logical CPU threads, and uses an adaptive batch size.

### Force CPU and limit threads

```bash
python test_vl_new.py test5str.pdf --device cpu --threads 8 --batch-size 2
```

This is useful when the machine is shared with other workloads or when too many OpenMP threads cause contention.

### Force a specific GPU

```bash
python test_vl_new.py test5str.pdf --device gpu:0 --batch-size 8
```

Use this when multiple accelerators are present or when auto-selection does not choose the expected device.

### Faster PDF rendering with lower resolution

```bash
python test_vl_new.py test5str.pdf --dpi 120
```

Lower DPI reduces render time and RAM use. If recognition quality drops, return to `150` or try a higher value such as `200`.

### Use an accelerated VLM server

```bash
python test_vl_new.py test5str.pdf \
  --vl-rec-backend vllm-server \
  --vl-rec-server-url http://localhost:8118/v1 \
  --vl-rec-max-concurrency 4
```

Use this mode only after starting a compatible local VLM inference server. It is intended for high-throughput setups where the VLM part is served separately.

### Disable layout detection for simple text-only input

```bash
python test_vl_new.py scan.png --no-layout
```

This can reduce overhead when page structure is not needed.

### Enable preprocessing for rotated or warped scans

```bash
python test_vl_new.py bad_scan.pdf --doc-preprocess
```

This is slower, but may improve quality for rotated pages or distorted scans.

## Tuning notes

- The biggest speed wins usually come from using a compatible GPU build of PaddlePaddle and keeping the default PaddleOCR engine instead of forcing `transformers`.
- `--threads` should not always be set to the highest possible value. On some CPUs, using fewer threads can be faster because it avoids memory-bandwidth and OpenMP scheduling contention.
- `--dpi` has a direct effect on image size. For large PDFs, test `120`, `150`, and `200` DPI on a representative document and compare both speed and quality.
- Keep `--doc-preprocess` disabled unless the input really needs orientation correction or unwarping.
- Increase `--batch-size` carefully. Larger batches can improve GPU throughput but may exhaust VRAM/RAM.

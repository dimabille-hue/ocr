# Direct PaddleOCR OCR

`direct_paddle_ocr_v6.py` — отдельный упрощённый CLI-скрипт для распознавания текста из PDF и изображений через PaddleOCR 3.x. Для русского языка скрипт по умолчанию оставляет `--ocr-version PP-OCRv6`, но принудительно выбирает кириллическую модель распознавания `cyrillic_PP-OCRv5_mobile_rec`, потому что официальная документация PP-OCRv6 описывает встроенную модель распознавания как модель для 50 языков: китайский, английский, японский и 46 языков на латинице.

Скрипт нужен, когда требуется только сырой OCR-текст без VL-разметки документа. Для русскоязычных кадастровых, технических и похожих сканов по умолчанию используется связка `--ocr-version PP-OCRv6 --lang ru --text-recognition-model-name cyrillic_PP-OCRv5_mobile_rec`. Это даёт PP-OCRv6-пайплайн/детекцию и явную кириллическую модель распознавания.

## Установка зависимостей

```bash
python -m pip install paddleocr pymupdf opencv-python numpy
```

Для GPU установите подходящую сборку PaddlePaddle под вашу версию CUDA по официальной инструкции PaddlePaddle/PaddleOCR.

## Быстрый запуск

PDF по умолчанию `test.pdf`, результат в `ocr_result.txt`:

```bash
python direct_paddle_ocr_v6.py
```

Указать файл явно:

```bash
python direct_paddle_ocr_v6.py test.pdf
python direct_paddle_ocr_v6.py scan.png --output scan.txt
```

Для русского документа рекомендуется явно оставить русский язык:

```bash
python direct_paddle_ocr_v6.py test.pdf --lang ru --ocr-version PP-OCRv6 --pdf-dpi 300 --preprocess grayscale
```

## Все ключи запуска CLI

| Ключ | По умолчанию | Описание |
| --- | --- | --- |
| `input` | `test.pdf` | Входной PDF или изображение. Поддерживаются PDF и распространённые изображения: BMP, JPEG, PNG, WebP, TIFF, PNM и варианты этих форматов. |
| `--output PATH` | `ocr_result.txt` | UTF-8 файл, куда сохраняется распознанный текст. |
| `--device DEVICE` | `cpu` | Устройство PaddleOCR: `cpu`, `gpu`, `gpu:0`, `xpu` и т.д. |
| `--lang LANG` | `ru` | Язык распознавания. Для русского текста используйте `ru`; скрипт по этому значению автоматически выбирает кириллическую recognition-модель, если не задан `--text-recognition-model-name`. |
| `--ocr-version VERSION` | `PP-OCRv6` | Семейство/версия OCR-пайплайна PaddleOCR. По умолчанию используется `PP-OCRv6`. |
| `--text-recognition-model-name MODEL` | для `--lang ru`: `cyrillic_PP-OCRv5_mobile_rec`; иначе авто | Явная модель распознавания текста. Для русского языка используется принудительно, чтобы не получить английско-латинское распознавание. |
| `--cache-dir DIR` | Windows: `C:/Temp/.paddle`; Linux/macOS: `./paddle_cache` | Каталог кэша Paddle. Для PaddleX внутри него используется подкаталог `paddlex`; на Windows также задаются переменные окружения, чтобы обойти проблемы с кириллическим путём профиля пользователя. |
| `--pdf-dpi N` | `300` | DPI рендера PDF-страниц перед OCR. Для сканов с мелким текстом попробуйте `300` или `400`. Используется только если не задан `--zoom`. |
| `--zoom N` | не задан | Альтернативный коэффициент рендера PDF через PyMuPDF. Если указан, переопределяет `--pdf-dpi`. Например, `--zoom 4` примерно соответствует 288 DPI. |
| `--preprocess {none,grayscale,binarize}` | `grayscale` | Предобработка изображения перед OCR. `none` — без обработки; `grayscale` — перевод в оттенки серого; `binarize` — адаптивная бинаризация для бледных/шумных сканов. |
| `--enable-doc-orientation` | выключено | Включить классификацию ориентации документа в PaddleOCR. Может помочь для повёрнутых страниц, но замедляет запуск/инференс. |
| `--enable-doc-unwarping` | выключено | Включить исправление деформаций документа. Может помочь для фотографий/искривлённых страниц, но не всегда полезно для ровных сканов. |
| `--enable-textline-orientation` | выключено | Включить классификацию ориентации текстовых строк. Обычно не нужно для ровных русских PDF-сканов. |
| `--debug-images-dir DIR` | не задан | Сохранить отрендеренные и предобработанные PNG-картинки, которые фактически отправляются в OCR. Полезно для диагностики DPI и `--preprocess`. |
| `--no-print-result` | выключено | Не печатать весь распознанный текст в консоль, только сохранить его в `--output`. |
| `-h`, `--help` | — | Показать встроенную справку CLI. |

## Примеры подбора качества

### Базовый русский OCR на CPU

```bash
python direct_paddle_ocr_v6.py test.pdf --output ocr_result.txt --device cpu --lang ru --ocr-version PP-OCRv6
```

### Повысить DPI для мелкого текста

```bash
python direct_paddle_ocr_v6.py test.pdf --lang ru --ocr-version PP-OCRv6 --pdf-dpi 400
```

### Попробовать бинаризацию для бледного скана

```bash
python direct_paddle_ocr_v6.py test.pdf --lang ru --ocr-version PP-OCRv6 --pdf-dpi 400 --preprocess binarize
```

### Сохранить изображения, которые ушли в OCR

```bash
python direct_paddle_ocr_v6.py test.pdf --debug-images-dir debug_ocr_images --no-print-result
```

Откройте PNG из `debug_ocr_images/`: если текст слишком мелкий, увеличьте `--pdf-dpi`; если буквы стали рваными после бинаризации, вернитесь к `--preprocess grayscale` или `--preprocess none`.

### Включить исправление ориентации/деформации

```bash
python direct_paddle_ocr_v6.py rotated_scan.pdf \
  --enable-doc-orientation \
  --enable-textline-orientation \
  --enable-doc-unwarping
```

Используйте эти ключи только для проблемных сканов: на ровных документах они обычно не нужны и могут замедлить обработку.

## Что делать, если русский текст распознаётся плохо

1. Проверьте, что используется `--lang ru`. В логе и `--help` должно быть видно, что для русского автоматически выбирается `cyrillic_PP-OCRv5_mobile_rec` при `--ocr-version PP-OCRv6`.
2. Попробуйте увеличить `--pdf-dpi` до `400`.
3. Сравните `--preprocess grayscale`, `--preprocess none` и `--preprocess binarize`.
4. Используйте `--debug-images-dir`, чтобы увидеть реальное изображение, отправляемое в OCR.
5. Для повёрнутых или сфотографированных страниц попробуйте `--enable-doc-orientation`, `--enable-textline-orientation` и `--enable-doc-unwarping`.

## Выходной файл

Для PDF результат разделяется маркерами страниц:

```text
--- СТРАНИЦА 1 ---
...

--- СТРАНИЦА 2 ---
...
```

Для изображения сохраняется только распознанный текст без маркера страницы.

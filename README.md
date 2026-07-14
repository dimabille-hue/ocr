# Консольная утилита PaddleOCR-VL 1.6

`test_vl_new.py` — это консольная утилита для локального распознавания PDF-файлов и изображений через PaddleOCR-VL 1.6. Скрипт заранее настраивает параметры Paddle/OpenMP для CPU до импорта нативных библиотек, при необходимости использует автоопределение GPU, рендерит страницы PDF напрямую в оперативную память, запускает `PaddleOCRVL` и сохраняет JSON с разметкой документа и распознанный Markdown-текст.

## Требования

Установите нативные и runtime-зависимости, подходящие для вашего компьютера:

```bash
python -m pip install paddleocr pymupdf opencv-python numpy
```

Для ускорения на GPU установите сборку PaddlePaddle, соответствующую вашей версии CUDA, согласно официальным инструкциям PaddlePaddle/PaddleOCR. Если команда `nvidia-smi` доступна и успешно выполняется, утилита выберет увеличенный batch size по умолчанию.

## Базовый запуск

```bash
python test_vl_new.py path/to/document.pdf
```

Если путь к входному файлу не указан, утилита ищет `test.pdf`. Если `test.pdf` отсутствует, но в текущей директории есть ровно один PDF-файл, будет использован он.

По умолчанию результаты сохраняются в директорию `output_results/`:

- `recognized_layout.json` — отфильтрованные координаты блоков разметки по страницам.
- `recognized_text.md` — распознанный текст/HTML/Markdown по страницам.

## Ключи командной строки

| Ключ | Значение по умолчанию | Описание |
| --- | --- | --- |
| `input` | `test.pdf` или единственный PDF в текущей директории | Путь к PDF или изображению для распознавания. Поддерживаются распространённые форматы изображений: BMP/JPEG/PNG/WebP/TIFF/PNM и их варианты. |
| `--output-dir DIR` | `output_results` | Директория для файлов `recognized_layout.json` и `recognized_text.md`. |
| `--pipeline-version VERSION` | `v1.6` | Версия пайплайна PaddleOCR-VL, передаваемая в `PaddleOCRVL`. |
| `--engine {auto,paddle,paddle_static,paddle_dynamic,transformers}` | `auto` | `auto` и `paddle` используют стандартный движок PaddleOCR. Для CPU-only можно отдельно протестировать `paddle_static` и `paddle_dynamic`; `transformers` стоит включать только если этот backend действительно нужен. |
| `--device DEVICE` | `auto` | В режиме `auto` устройство не задаётся принудительно, и PaddleOCR может выбрать лучший доступный backend. Можно указать `cpu`, `gpu`, `gpu:0`, `xpu`, `dcu` и т.д. |
| `--threads N` | все логические CPU | Количество CPU-потоков именно для PaddleOCR inference. Устанавливает `CPU_NUM_THREADS`, настраивает OpenCV и передаётся в `PaddleOCRVL` как `cpu_threads`. |
| `--omp-threads N` | `1` | Количество потоков OpenMP/BLAS: `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `NUMEXPR_NUM_THREADS`. По умолчанию `1`, чтобы убрать предупреждение PaddlePaddle про data parallel и избежать oversubscription. |
| `--enable-hpi` | выключено | Включает официальный режим high-performance inference PaddleOCR. Для CPU-only стоит протестировать вместе с `--device cpu`. |
| `--disable-mkldnn` | выключено | Отключает MKL-DNN CPU-ускорение. По умолчанию MKL-DNN включён через параметр `enable_mkldnn=True`. Используйте только для диагностики или если сборка PaddlePaddle работает нестабильно. |
| `--mkldnn-cache-capacity N` | `32` | Размер кэша MKL-DNN для CPU inference, передаваемый в `PaddleOCRVL` как `mkldnn_cache_capacity`. Большее значение может ускорить повторяющиеся операции, но увеличивает потребление памяти. |
| `--use-queues` / `--no-use-queues` | `--use-queues` | Включает/отключает внутренние очереди PaddleOCR для асинхронной обработки этапов PDF/layout/VLM. Для больших PDF обычно лучше оставить включённым. |
| `--render-mode {ram,paddle}` | `ram` | `ram` заранее рендерит PDF в NumPy-массивы, как раньше. `paddle` передаёт путь к файлу напрямую в PaddleOCR, чтобы использовать встроенную обработку PDF и очереди. |
| `--stream` | выключено | Использует `predict_iter()` при наличии метода, чтобы получать результаты итератором и меньше нагружать память на больших документах. |
| `--min-pixels N` | PaddleOCR default | Минимальное число пикселей входа VL-модели. Значение `0` не передаёт параметр в PaddleOCR. |
| `--max-pixels N` | PaddleOCR default | Максимальное число пикселей входа VL-модели. На CPU уменьшение значения может заметно ускорить обработку ценой качества мелкого текста. |
| `--batch-size N` | GPU: `8`; CPU: `4` | Batch size для `pipeline.predict`. Фактическое значение ограничивается количеством страниц/изображений во входном файле. |
| `--dpi N` | `150` | DPI для рендера PDF. Меньшие значения быстрее и требуют меньше памяти; большие значения могут улучшить качество распознавания мелкого текста. |
| `--cache-dir DIR` | Linux/macOS: `./paddle_cache`; Windows: `C:/Temp/.paddle` и `C:/Temp/.paddlex` | Директория кэша Paddle. На Windows без `--cache-dir` принудительно задаются `PADDLE_HOME=C:/Temp/.paddle`, `PADDLE_PDX_HOME=C:/Temp/.paddlex`, а также `HOME`/`USERPROFILE`/`HOMEDRIVE`/`HOMEPATH` указывают на `C:/Temp`, чтобы PaddleX не искал `.paddlex/official_models` в профиле пользователя с кириллицей. Если указать `--cache-dir`, `PADDLE_HOME` будет равен этому пути, а `PADDLE_PDX_HOME` — поддиректории `paddlex`. |
| `--no-layout` | выключено | Отключает распознавание структуры/layout, если нужен только сырой текст. Может уменьшить объём вычислений для простых документов. |
| `--doc-preprocess` | выключено | Включает классификацию ориентации документа и исправление деформаций. Может улучшить качество плохих сканов, но замедляет обработку, поэтому по умолчанию выключено. |
| `--vl-rec-backend BACKEND` | не задано | Опциональный backend ускоренного VLM-сервера, например `vllm-server`, если используется внешний сервер инференса. |
| `--vl-rec-server-url URL` | не задано | URL ускоренного VLM-сервера, например `http://localhost:8118/v1`. |
| `--vl-rec-max-concurrency N` | не задано | Максимальное количество параллельных запросов к VLM-серверу при использовании `--vl-rec-backend`. |
| `-h`, `--help` | — | Вывести полную справку по CLI. |

## Примеры запуска для производительности

### Быстрый локальный auto-режим

```bash
python test_vl_new.py test5str.pdf
```

Начните с этого варианта. Он использует стандартный движок PaddleOCR, не принуждает CPU/GPU вручную, задействует все логические CPU-потоки и выбирает адаптивный batch size.

### Принудительно использовать CPU и ограничить потоки

```bash
python test_vl_new.py test5str.pdf --device cpu --threads 8 --omp-threads 1 --batch-size 2 --enable-hpi
```

Полезно, если компьютер параллельно занят другими задачами или слишком большое число OpenMP-потоков создаёт конкуренцию за ресурсы.


### Сравнить движки Paddle на CPU

```bash
python test_vl_new.py test5str.pdf --device cpu --engine paddle_static --threads 8 --enable-hpi
python test_vl_new.py test5str.pdf --device cpu --engine paddle_dynamic --threads 8 --enable-hpi
```

На разных CPU быстрее может оказаться разный вариант движка, поэтому `paddle_static` и `paddle_dynamic` лучше сравнивать на вашем документе.

### Передать PDF напрямую в PaddleOCR и включить streaming

```bash
python test_vl_new.py test5str.pdf --device cpu --render-mode paddle --stream --use-queues
```

Этот режим полезен для больших PDF: PaddleOCR сам обрабатывает путь к файлу, а `--stream` позволяет получать результаты через итератор.

### Ограничить размер входа VL-модели на CPU

```bash
python test_vl_new.py test5str.pdf --device cpu --max-pixels 1600000
```

Меньший `--max-pixels` обычно ускоряет CPU-инференс и снижает расход RAM, но может ухудшить распознавание мелкого текста.

### Принудительно использовать конкретную GPU

```bash
python test_vl_new.py test5str.pdf --device gpu:0 --batch-size 8
```

Используйте этот вариант, если в системе несколько ускорителей или автоопределение выбрало не то устройство.

### Ускорить рендер PDF за счёт меньшего разрешения

```bash
python test_vl_new.py test5str.pdf --dpi 120
```

Меньший DPI сокращает время рендера и расход оперативной памяти. Если качество распознавания ухудшилось, вернитесь к `150` или попробуйте более высокое значение, например `200`.

### Использовать ускоренный VLM-сервер

```bash
python test_vl_new.py test5str.pdf \
  --vl-rec-backend vllm-server \
  --vl-rec-server-url http://localhost:8118/v1 \
  --vl-rec-max-concurrency 4
```

Используйте этот режим только после запуска совместимого локального VLM-сервера инференса. Он предназначен для высокопроизводительных конфигураций, где VLM-часть обслуживается отдельным сервером.

### Отключить layout для простого текстового изображения

```bash
python test_vl_new.py scan.png --no-layout
```

Это может снизить накладные расходы, если структура страницы не нужна.

### Включить preprocessing для повёрнутых или деформированных сканов

```bash
python test_vl_new.py bad_scan.pdf --doc-preprocess
```

Этот режим медленнее, но может улучшить качество для повёрнутых страниц или искажённых сканов.

## Рекомендации по настройке скорости

- Для CPU-only режима используйте `--device cpu`, подберите `--threads`, оставьте MKL-DNN включённым и отдельно протестируйте `--enable-hpi`. `--omp-threads` лучше начинать с `1`, чтобы не получить предупреждение PaddlePaddle и конкуренцию потоков.
- Для больших PDF попробуйте `--render-mode paddle --stream --use-queues`, чтобы задействовать встроенную обработку PDF и не рендерить весь документ в RAM заранее.
- Для ускорения VL-части на CPU тестируйте `--max-pixels`: чем меньше лимит, тем быстрее обработка, но тем выше риск потери качества на мелком тексте.
- На Windows кэш по умолчанию вынесен в `C:/Temp/.paddle` и `C:/Temp/.paddlex`, а home-переменные процесса указывают на `C:/Temp`, чтобы PaddleX не использовал путь профиля пользователя с русскими символами.
- Самый заметный прирост скорости обычно даёт совместимая GPU-сборка PaddlePaddle и использование стандартного движка PaddleOCR вместо принудительного `transformers`.
- `--threads` не всегда нужно выставлять в максимально возможное значение. На некоторых CPU меньшее число потоков работает быстрее из-за меньшей конкуренции за память и меньших накладных расходов OpenMP.
- `--dpi` напрямую влияет на размер изображений. Для больших PDF протестируйте `120`, `150` и `200` DPI на типовом документе и сравните скорость с качеством.
- Держите `--doc-preprocess` выключенным, если входным данным не требуется исправление ориентации или деформаций.
- Увеличивайте `--batch-size` осторожно. Большие batch size могут повысить throughput на GPU, но способны исчерпать VRAM/RAM.

## Альтернативный прямой PP-OCRv6 OCR

`direct_paddle_ocr_v6.py` — более простой скрипт для случаев, когда нужен только обычный OCR-текст без VL-разметки документа. Он использует актуальный API PaddleOCR 3.x: `PaddleOCR(..., ocr_version="PP-OCRv6", lang="ru")` и вызов `predict()` вместо устаревшего `ocr(..., cls=...)`. По умолчанию выбран русский язык распознавания (`--lang ru`), так как для русскоязычных кадастровых/технических документов английская модель распознавания даёт очень плохой результат.

Базовый запуск:

```bash
python direct_paddle_ocr_v6.py test.pdf
```

Результат печатается в консоль и сохраняется в `ocr_result.txt`. Поддерживаются PDF и те же распространённые форматы изображений, что и в основном VL-скрипте.

Полезные параметры:

| Ключ | Значение по умолчанию | Описание |
| --- | --- | --- |
| `input` | `test.pdf` | Путь к PDF или изображению. |
| `--output PATH` | `ocr_result.txt` | Файл для сохранения распознанного UTF-8 текста. |
| `--device DEVICE` | `cpu` | Устройство PaddleOCR: `cpu`, `gpu`, `gpu:0` и т.д. |
| `--lang LANG` | `ru` | Язык модели распознавания. Для приложенного документа нужен `ru`, иначе кириллица распознаётся как латиница/мусор. |
| `--cache-dir DIR` | Linux/macOS: `./paddle_cache`; Windows: `C:/Temp/.paddle` и `C:/Temp/.paddlex` | Директория кэша Paddle/PaddleX. |
| `--pdf-dpi N` | `300` | DPI рендера PDF-страниц. Для сканов с мелким русским текстом 300 DPI обычно лучше прежнего рендера около 144 DPI. |
| `--zoom N` | не задан | Необязательный коэффициент рендера PDF-страниц; если задан, переопределяет `--pdf-dpi`. |
| `--preprocess {none,grayscale,binarize}` | `grayscale` | Предобработка изображения перед OCR. `grayscale` обычно стабильнее для сканов, `binarize` можно попробовать для бледного/шумного текста. |

Примеры:

```bash
python direct_paddle_ocr_v6.py test5str.pdf --output ocr_result.txt --device cpu --lang ru
python direct_paddle_ocr_v6.py scan.png --output scan.txt --device gpu:0 --lang ru
python direct_paddle_ocr_v6.py test.pdf --pdf-dpi 400 --preprocess binarize
```

Если качество на конкретном скане всё ещё низкое, сначала пробуйте `--pdf-dpi 400`, затем `--preprocess binarize`; для документов с таблицами иногда лучше оставить `--preprocess grayscale` или `--preprocess none`.

На Windows скрипт до импорта PaddleOCR задаёт `PADDLE_HOME`, `PADDLE_PDX_HOME`, `PADDLE_PDX_CACHE_HOME`, отключает проверку источника моделей PaddleX и предупреждения Paddle, чтобы избежать проблем с кэшем в профилях пользователей с кириллическими путями.

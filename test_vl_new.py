import os
import json
import time
import multiprocessing
from pathlib import Path

# ЖЕЛЕЗНЫЕ ИМПОРТЫ ДЛЯ ИСКЛЮЧЕНИЯ NAMEERROR
import cv2
import numpy as np

# Фиксируем абсолютный старт выполнения всей задачи
global_start_time = time.time()

# --- ШАГ 0: АГРЕССИВНОЕ АППАРАТНОЕ УСКОРЕНИЕ CPU И ПУТИ КЭША ---
os.environ["PADDLE_HOME"] = "C:\\Temp\\.paddle"
os.environ["PADDLE_PDX_HOME"] = "C:\\Temp\\.paddlex"
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
os.environ["PADDLE_DISABLE_WARNINGS"] = "1"

# Вычисляем максимальное число потоков процессора для OpenMP
cpu_cores = max(1, multiprocessing.cpu_count())
os.environ["CPU_NUM_THREADS"] = str(cpu_cores)
os.environ["OMP_NUM_THREADS"] = str(cpu_cores)
os.environ["FLAGS_allocator_strategy"] = "naive_best_fit"

# Патч кириллицы профиля Windows
from pathlib import Path as LocalPath

os.path.expanduser = lambda path: "C:\\Temp" if path == "~" else path
LocalPath.home = lambda: LocalPath("C:\\Temp")

print(f"=== ШАГ 1: Инициализация нативного ИИ-процессора PaddleOCR-VL ===")
from paddleocr import PaddleOCRVL

# Запускаем официальный пайплайн на движке transformers
pipeline = PaddleOCRVL(engine="transformers", pipeline_version="v1.6")
print("ИИ-пайплайн и С++ процессор изображений успешно прогреты!")

print("\n=== ШАГ 2: Подготовка многостраничного PDF в оперативной памяти (NumPy) ===")
input_file = "test.pdf"  # Наш целевой файл в корне проекта

if not os.path.exists(input_file):
    print(f"ОШИБКА: Файл {input_file} не найден в корне проекта! Положите туда ваш PDF.")
    exit()

images_in_ram = []

if input_file.lower().endswith(".pdf"):
    import fitz  # PyMuPDF

    pdf_doc = fitz.open(input_file)
    total_pages = pdf_doc.page_count
    print(f"Файл опознан как PDF. Всего страниц: {total_pages}")
    print("Рендеринг страниц напрямую в массивы NumPy (RAM)...")

    start_prep = time.time()
    for page_idx in range(total_pages):
        page = pdf_doc.load_page(page_idx)
        pix = page.get_pixmap(dpi=150)

        # Превращаем байты PyMuPDF напрямую в NumPy ndarray в памяти
        img_np = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)

        # Переводим в стандартный BGR формат
        if pix.n == 3:
            img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        elif pix.n == 1:
            img_np = cv2.cvtColor(img_np, cv2.COLOR_GRAY2BGR)

        images_in_ram.append(img_np)
    print(f"Все страницы отрендерены в ОЗУ за {time.time() - start_prep:.2f} sec.")
else:
    img_np = cv2.imread(input_file)
    if img_np is None:
        print(f"ОШИБКА: Не удалось прочитать изображение {input_file}")
        exit()
    images_in_ram.append(img_np)
    total_pages = 1

print("\n=== ШАГ 3: Запуск сквозного инференса через C++ ImageProcessor ===")
print(f"Отправляем массив из {len(images_in_ram)} страниц в конвейер...")
print("Внимание! Процессор загрузится на 100% по OpenMP. Пожалуйста, подождите...")

start_inference_time = time.time()

# Монолитный параллельный вызов на весь массив документов из ОЗУ [0_1.1]
output = pipeline.predict(images_in_ram, batch_size=min(8, len(images_in_ram)), layout=True)

total_inference_time = time.time() - start_inference_time
print(f"\n[УСПЕХ]: ИИ-инференс всего документа завершен за {total_inference_time:.2f} сек.!")
print(f"Средняя скорость: {total_inference_time / total_pages:.2f} сек. на одну страницу.")

print("\n=== ШАГ 4: Сборка результатов с фильтрацией тяжелых объектов ===")
export_layout_data = {}
final_markdown_text = ""

# ОФИЦИАЛЬНЫЙ ЧЕРНЫЙ СПИСОК: Исключаем тяжелую графику, формулы, печати и колонтитулы
DISCARD_CLASSES = {"figure", "equation", "seal", "sign", "header", "footer", "page_number", "footnote"}

for idx, res in enumerate(output):
    print(f"Обработка результатов страницы {idx + 1}...")
    page_key = f"page_{idx + 1}"
    export_layout_data[page_key] = []

    # 1. Извлекаем ИИ-координаты разметки макета с фильтрацией объектов [0_1.2]
    if hasattr(res, 'json') and isinstance(res.json, dict):
        res_data = res.json.get('res', {})
        layout_res = res_data.get('layout_det_res', {})
        boxes = layout_res.get('boxes', [])

        for box_info in boxes:
            label = box_info.get('label', '').lower()

            # ФИЛЬТРАЦИЯ: Если объект в черном списке — полностью игнорируем его
            if label in DISCARD_CLASSES:
                print(f"  -> Страница {idx + 1}: Исключен тяжелый объект [{label}]")
                continue

            if 'coordinate' in box_info:
                # Добавляем только полезные блоки (текст, таблицы, списки) [0_1.2]
                export_layout_data[page_key].append(box_info['coordinate'])
    else:
        print(f"  -> Страница {idx + 1}: Данные разметки макета пустые")

    # 2. Извлекаем сгенерированный текст (HTML-таблицы или Markdown) [0_1.1]
    final_markdown_text += f"\n\n<!-- START OF PAGE {idx + 1} -->\n"
    if hasattr(res, 'html') and res.html:
        raw_html = str(res.html.get('html', res.html) if isinstance(res.html, dict) else res.html)
        final_markdown_text += raw_html
    elif hasattr(res, 'markdown') and isinstance(res.markdown, dict):
        final_markdown_text += res.markdown.get('markdown_texts', '')

print("\n=== ШАГ 5: Проверка директории и запись результатов в файлы ===")
output_dir = "output_results"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
    print(f"Создана директория для сохранения результатов: {output_dir}")

json_out_file = os.path.join(output_dir, "recognized_layout.json")
md_out_file = os.path.join(output_dir, "recognized_text.md")

# Безопасное сохранение файлов без ломающихся регулярных выражений
with open(json_out_file, "w", encoding="utf-8") as f_json:
    json.dump(export_layout_data, f_json, indent=4, ensure_ascii=False)

with open(md_out_file, "w", encoding="utf-8") as f_md:
    f_md.write(final_markdown_text.strip())

print(f"✔ Структура блоков записана в: {os.path.abspath(json_out_file)}")
print(f"✔ Текст и таблицы записаны в: {os.path.abspath(md_out_file)}")

# Расчитываем и выводим итоговый хронометраж всей программы
global_elapsed_time = time.time() - global_start_time
print("\n" + "=" * 60)
print(f"⏱️ ВРЕМЯ ВЫПОЛНЕНИЯ ВСЕЙ ЗАДАЧИ: {global_elapsed_time:.2f} сек.")
print("=" * 60)
print("\n=== Консольный конвейер успешно завершен! ===")
# rgbt-aug

Аугментации пар RGB + ИК для детекции людей на LLVIP и экспорт разметки в Pascal VOC XML.

Все алгоритмы написаны на NumPy. OpenCV используется только для чтения и записи изображений, интерполяции в геометрических преобразованиях и для сверки результатов в тестах.

## Установка

```bash
pip install -r requirements.txt
pytest -q
```

Для обучения RGBT нужен форк YOLOv11-RGBT (тот же, что в `multispectral_uav_detection`). RGB и ИК обучаются на обычной Ultralytics.

## Данные

LLVIP в исходном виде:

```
LLVIP/
  visible/{train,test}/<id>.jpg
  infrared/{train,test}/<id>.jpg
  Annotations/<id>.xml
```

Координаты в исходных VOC 1-based, включительные. Разбиение train/val по сценам лежит в `splits/` (взято из `multispectral_uav_detection`), test — официальный.

## Алгоритмы

| № | Класс | Модальности | Двигает рамки |
|---|---|---|---|
| 1 | GaussianNoise | RGB, ИК | нет |
| 2 | RayleighNoise | ИК | нет |
| 3 | ExponentialNoise | ИК | нет |
| 4 | MeanFilter | RGB, ИК | нет |
| 5 | GaussianFilter | RGB, ИК | нет |
| 6 | MedianFilter | RGB, ИК | нет |
| 7 | HistEqualization (global / CLAHE) | RGB по Y, ИК | нет |
| 8 | StatColorTransfer | RGB | нет |
| 9 | YIQAugment | RGB | нет |
| 10 | GrayBinary | RGB | нет |
| 11 | ColorRestoration | RGB | нет |
| 12 | EdgeUnsharp (Собель / Превитт) | RGB, ИК | нет |
| 13 | PatchBlend | пара | нет |
| 14 | HorizontalFlip, VerticalFlip, Rotate, Scale, Translate, Shear, CropResize | пара | да |
| 15 | BilateralFilter | RGB, ИК | нет |
| 16 | IRSimulation | RGB → ИК | копирует рамки RGB |

Полная таблица с диапазонами параметров: `python -m scripts.describe` → `docs/algorithms.md`.

Правила:
- шумы, фильтры и цвет применяются к каждой модальности отдельно, параметры сэмплируются для каждой своей;
- геометрия и PatchBlend сэмплируются один раз и применяются к обоим кадрам;
- после пайплайна рамки обрезаются по кадру, слишком маленькие и почти невидимые отбрасываются (`BoxFilter`), доля отброшенных пишется в `stats.json`;
- случайность только через seed: кадр i, копия k получает seed + i * copies + k; всё, что применено, пишется в `manifest.jsonl`.

## Разметка

Внутри — `Box` (x1, y1, x2, y2 в пикселях, полуинтервал, класс, occluded, truncated, difficult, track_id) и `Sample` (пара кадров и рамки для каждой модальности).

Экспорт в VOC: файл на кадр и модальность, `<id>_rgb.xml` и `<id>_ir.xml`. Координаты переводятся в 1-based включительные (`xmin = x1 + 1`, `xmax = x2`) и пишутся с 4 знаками, чтобы обратный импорт сходился с точностью 1e-3 px. `difficult = 1` ставится на RGB-копию рамки, если человек на RGB не виден (тёмная и однородная область). `track_id` пишется в блок `<extra>`.

Для обучения VOC переводится в YOLO txt (`build_dataset.py`).

## Запуск

Всё сразу:

```bash
LLVIP=/path/to/LLVIP FORK=/path/to/YOLOv11-RGBT MODALITY=rgbt WORKERS=8 ./run_all.sh
```

По шагам:

```bash
# 1. эталоны для цветокоррекции и восстановления цветности (20 самых тёмных кадров train)
python -m scripts.reference_stats --llvip $LLVIP --out out/reference_stats.json

# 2. аугментированные копии train
python -m scripts.generate --llvip $LLVIP --config configs/geometry.yaml --out out/aug_geometry --workers 8
python -m scripts.generate --llvip $LLVIP --config configs/full.yaml --out out/aug_full --workers 8

# 3. датасеты для трёх режимов: train = оригиналы + аугментированные копии
python -m scripts.build_dataset --llvip $LLVIP --out out/yolo_none
python -m scripts.build_dataset --llvip $LLVIP --aug out/aug_geometry --out out/yolo_geometry
python -m scripts.build_dataset --llvip $LLVIP --aug out/aug_full --out out/yolo_full

# 4. обучение, встроенные аугментации Ultralytics выключены
python -m scripts.train --data out/yolo_none --mode none --modality rgbt --fork $FORK

# 5. метрики на официальном тесте: mAP@0.5, mAP@0.5:0.95, recall по размерам
python -m scripts.evaluate --weights runs/none_rgbt_seed0/weights/best.pt \
    --data out/yolo_none --modality rgbt --llvip $LLVIP --fork $FORK --out results/none_rgbt.json

# 6. проверка экспорта: координаты после записи/чтения и разница метрик
python -m scripts.check_export --llvip $LLVIP --aug out/aug_full --preds runs/eval/full_rgbt/labels

# 7. итоговая таблица и картинки для отчёта
python -m scripts.summary
python -m scripts.examples --llvip $LLVIP --pair 190001 --split test \
    --reference out/reference_stats.json --out docs/img
```

Быстрая проверка на нескольких кадрах: `--limit 20` у `generate.py`.

## Результаты

LLVIP, официальный test: 3463 пары. Модель YOLO11s-RGBT-midfusion-P3, модальность RGBT, seed 0, встроенные аугментации Ultralytics выключены. Метрики считает `rgbt_aug/metrics.py`: AP по 101 точке, как в COCO; recall при IoU 0.5; размеры по площади рамки: S < 32², M < 96², L ≥ 96².

| Режим | mAP@0.5 | mAP@0.5:0.95 | Recall | Recall S | Recall M | Recall L |
|---|---|---|---|---|---|---|
| none | 0.7322 | 0.4127 | 0.6972 | — | 0.1209 | 0.7261 |
| geometry | 0.9058 | 0.5227 | 0.8339 | — | 0.1738 | 0.8670 |
| full | 0.9148 | 0.5280 | 0.8830 | — | 0.4383 | 0.9054 |

Recall S не определён: в test нет рамок площадью меньше 32².

При генерации аугментированных копий train (10251 пара) отброшено 3602 рамки из 60194, это 6.0 %. Для geometry и full доля одна и та же: геометрия в обоих конфигах стоит первой и получает те же seed, а остальные алгоритмы рамки не двигают.

Проверка экспорта VOC: максимальная ошибка координат после записи и чтения 0 px (42437 рамок LLVIP и 56592 аугментированных), разница mAP до и после экспорта 0.

Исходные числа: `results/*.json`, `results/summary.md`, `results/export_check.json`.

## Структура

```
rgbt_aug/
  types.py       Box, Sample
  base.py        Augmentation, Compose
  ops/filters.py свёртки, медиана, билатеральный фильтр, градиенты
  ops/color.py   эквализация, CLAHE, YIQ, Оцу
  augs/          алгоритмы
  boxes.py       фильтр рамок
  export/        VOC и YOLO
  manifest.py
  metrics.py     AP@0.5, AP@0.5:0.95, recall по размерам
  llvip.py       чтение LLVIP, флаг difficult
  config.py      сборка пайплайна из yaml
configs/         classes.yaml, geometry.yaml, full.yaml
scripts/         reference_stats, generate, build_dataset, train, evaluate, check_export, summary, examples, describe
splits/          train / val / test
tests/
```

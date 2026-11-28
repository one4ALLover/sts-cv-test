# Data

## Структура каталогов

- `raw/` — промежуточные данные и материалы для анализа датасета.
- `processed/` — подготовленный датасет в формате YOLO,
  разделённый на train, val и test.

Исходные изображения и оригинальные аннотации находятся
в `test_data/traffic_v5_mini/`.

Исправленные аннотации находятся
в `test_data/traffic_v5_corrected/labels/`.

Сгенерированные данные не хранятся в Git.

## Восстановление датасета

Из корневого каталога проекта выполнить:

```bash
python -m src.prepare_dataset --seed 42
```

После выполнения будут сформированы:

- `data/processed/images/`;
- `data/processed/labels/`;
- `data/processed/dataset.yaml`;
- `reports/dataset_report.md`;
- `reports/manifest.sha256`;
- `reports/samples/`.

Контрольные суммы SHA-256 позволяют проверить целостность
и воспроизводимость подготовленного датасета.

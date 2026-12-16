# Ранжирование объявлений Avito: решение

Итоговый результат на Stepik: NDCG@10 = 0.29754633 (10466 выдач).
Модель: CatBoostClassifier MultiClass на признаках выдачи и текста.

## Структура

- `solution/features.py`: загрузка данных и признаки
- `solution/train.py`: обучение модели, сохраняет `model.cbm` и `vectorizers.pkl`
- `solution/predict.py`: предсказание, `submission.csv` и упаковка через `pack_submission.py`

## Что нужно

Python 3.9+ и пакеты:

```bash
pip install numpy pandas catboost scikit-learn
```

Файлы `train.csv.gz` и `test.csv.gz` нужно положить в `input`.
Упаковщик `input/pack_submission.py` идет отдельно от папки с данными.

## Запуск локально

Из корня репозитория:

```bash
python solution/train.py --data-dir "input" --model-dir model
python solution/predict.py --data-dir "input" --model-dir model --output-dir output
```

`predict.py` по умолчанию берет упаковщик из `input/pack_submission.py`.
Если путь другой, передайте `--packer PATH`.

Результат:

- `output/submission.csv`: скоры для всех пар теста
- `output/submission-top10.txt`: упакованный ответ, его текст нужно отправить в Stepik

`predict.py` сам удаляет старый `output/submission-top10.txt` и вызывает `pack_submission.py`.

## Время работы

Замеры на Kaggle (4 CPU и GPU):

- признаки train: около 9 мин 17 с (557 с)
- признаки test: около 2 мин 6 с (126 с)
- обучение MultiClass (363 итерации, около 1.06 млн строк): около 15-30 с на GPU
- полный цикл train и predict: около 13-15 мин
- только predict: около 2.5-3 мин

Основное время занимает генерация признаков, она всегда идет на CPU. Обучение на GPU быстрое, на CPU дольше на несколько минут.
По умолчанию `train.py` учит на CPU. На Kaggle добавьте `--device gpu`; если GPU не хватает памяти (например, 4 ГБ), оставьте CPU.

## Модель и признаки

- 79 числовых признаков (список `FEATURES` в `solution/features.py`): `pctr`, цена, возраст, история пользователя, ранги и доли внутри выдачи, статистика текста, TF-IDF cosine (word и char), относительные признаки.
- TF-IDF обучается на уникальных `query` и `title` из train и сохраняется вместе с моделью, чтобы test считался с тем же словарем.
- Обучение только на выдачах, где есть хотя бы один `target > 0` (около 33% выдач).
- Метка: `target` 0 -> 0, 1 -> 1, 3 -> 2. Модель `CatBoostClassifier`, `loss_function="MultiClass"`, `iterations=363`, `depth=6`, `learning_rate=0.08`, `l2_leaf_reg=3.0`, `random_seed=42`.
- Скор: `P(target=1) + 3 * P(target=3)`.

Число итераций 363 выбрано по временной валидации на дне 4 (фолд B: дни 0-3 -> день 4).

## Проверка гипотез

Валидация только временная, без случайного разбиения. Фолд A: дни 0-2 -> 3-4, фолд B: дни 0-3 -> день 4.

| модель | A: 0-2 -> 3-4 | B: 0-3 -> 4 |
|---|---:|---:|
| pctr | 0.2628 | 0.2636 |
| YetiRank | 0.2969 | 0.2999 |
| CrossEntropy | 0.2975 | 0.3005 |
| MultiClass | 0.3003 | 0.3025 |

MultiClass лучший на обоих фолдах, поэтому выбран он. Бленды с YetiRank и CrossEntropy прироста не дали.
Итог на Stepik: 0.29754633 против 0.27519653 у прошлого решения.
Код валидации находится в `notebooks/experiments_kaggle.ipynb`.

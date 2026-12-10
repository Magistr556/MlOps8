# MLOps — Student Performance Prediction

## Описание проекта

Лабораторная работа №1 вариант 8
«Воспроизводимый проект: данные и пайплайн»

Цель проекта — собрать проект, результат которого воспроизводится другим
человеком на другой машине одной последовательностью команд, без переписки с автором.

Используется датасет Student Performance (UCI).
Целевая переменная — `G3`.

## Используемые технологии

- Python
- Pandas, NumPy
- Scikit-learn
- DVC
- DagsHub Storage
- Git и GitHub
- Ruff и pre-commit
- pytest
- uv

## Этапы ML-пайплайна
1. Prepare — загрузка и разделение исходных данных.
2. Featurize — обработка числовых и категориальных признаков.
3. Train — обучение модели Random Forest Regressor.
4. Evaluate — оценка качества модели с помощью MAE, RMSE и R².

## Установка и запуск
Клонирование репозитория:
```python
git clone https://github.com/Magistr556/MlOps8.git
cd MlOps8
```
## Установка зависимостей:
```python
pip install uv
uv sync --all-groups
```

## Получение данных из DagsHub Storage:
```python
dvc pull
```

## Запуск полного пайплайна:
```python
dvc repro
```

## Просмотр метрик:
```python
dvc metrics show
```

## Запуск тестов:
```python
pytest -v

## Проверка качества кода:
```python
pre-commit run --all-files
```

## Версионирование данных
Для хранения и версионирования исходных данных используется DVC.
Git хранит код, конфигурации и метафайлы DVC.
Сами данные размещаются в удалённом хранилище DagsHub.

Для восстановления конкретной версии проекта используются
Git-теги и команда:
```python
git checkout v1
dvc checkout
```

## Воспроизводимость
Параметры эксперимента задаются в params.yaml.
Зависимости между этапами определены в dvc.yaml.

Повторный запуск dvc repro не пересчитывает неизменившиеся
этапы пайплайна.


## Структура проекта

```text
MlOps8/
├── data/
│   ├── raw/
│   ├── processed/
│   └── features/
├── models/
├── notebooks/
├── reports/
├── src/
│   ├── prepare.py
│   ├── featurize.py
│   ├── train.py
│   └── evaluate.py
├── tests/
│   └── test_pipeline.py
├── params.yaml
├── dvc.yaml
├── dvc.lock
├── pyproject.toml
├── uv.lock
└── README.md
```

Лабораторная работа №2. Эксперименты и реестр моделей
Цель: расширить воспроизводимый ML-проект средствами MLflow: организовать отслеживание экспериментов, сравнение моделей, регистрацию лучшей модели и управление версиями через Model Registry.

## Используемые технологии
- MLflow — отслеживание экспериментов и регистрация моделей.
- DagsHub — удалённый сервер MLflow Tracking и хранилище артефактов.
- DVC — управление данными и воспроизводимостью пайплайна.
- Scikit-learn — обучение моделей машинного обучения.

## Интеграция MLflow
Для отслеживания экспериментов создан модуль `src/tracking.py`

В ходе обучения MLflow сохраняет:
- тип модели и название датасета;
- гиперпараметры Random Forest;
- обученную модель;
- информацию о входных данных и сигнатуру модели;
- версии основных библиотек Python.

На этапе оценки в тот же запуск MLflow записываются метрики MAE, RMSE и R², а также файл `reports/metrics.json`

Имя эксперимента: Student-Performance-Experiments.

Эксперименты доступны в DagsHub: https://dagshub.com/Magistr556/MlOps8.mlflow/#/experiments/0

## Проведённые эксперименты
Было проверено пять конфигураций Random Forest Regressor. Во всех экспериментах использовались одинаковые исходные данные и разбиение обучающей и тестовой выборок.
| № | n_estimators | max_depth | min_samples_split | MAE | RMSE | R² |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 200 | 10 | 2 | 1.203747 | 2.026207 | 0.799780 |
| 2 | 100 | 5 | 2 | 1.188930 | 1.973363 | 0.810088 |
| 3 | 300 | 15 | 2 | 1.198650 | 2.010578 | 0.802857 |
| 4 | 300 | без ограничения | 2 | 1.198650 | 2.010578 | 0.802857 |
| 5 | 500 | 10 | 4 | 1.182982 | 1.970856 | 0.810570 |

Лучший результат показал эксперимент №5.

### Лучшие гиперпараметры

```yaml
train:
  n_estimators: 500
  max_depth: 10
  min_samples_split: 4
  random_state: 42
  ```
## Структура проекта
```text
  MlOps8/
├── data/
│   ├── raw/
│   ├── processed/
│   └── features/
├── models/
├── notebooks/
├── reports/
│   ├── metrics.json
│   └── experiment_results.json
├── src/
│   ├── prepare.py
│   ├── featurize.py
│   ├── train.py
│   ├── evaluate.py
│   └── tracking.py
├── tests/
│   └── test_pipeline.py
├── params.yaml
├── dvc.yaml
├── dvc.lock
├── pyproject.toml
├── uv.lock
└── README.md
```

# Avito RNC — Автоматическое выделение самостоятельных услуг

Система автоматически определяет, какие микрокатегории присутствуют в объявлении,
нужно ли создавать дополнительные черновики и генерирует текст для каждого из них.

## Пайплайн

1. **Detection** — keyword-детектор на regex (longest-match), находит микрокатегории в тексте
2. **Classification** — Logistic Regression поверх e5-эмбеддингов + контекстные фичи, определяет самостоятельные услуги
3. **Generation** — LLM генерирует текст черновика для каждой самостоятельной услуги

## Метрики на test


| Метрика              | Значение |
| -------------------- | -------- |
| split_f1             | 0.9824   |
| split_precision      | 0.9710   |
| split_recall         | 0.9941   |
| shouldSplit_accuracy | 0.9978   |


## Установка

```bash
git clone https://github.com/Professor-MIREArti/avito-purple-2026.git 
cd avito_rnc

uv sync #если собираешься работать в jupyter notebook
```

## Переменные окружения

Скопируй `.env.example` в `.env` и заполни значения:

```bash
cp .env.example .env
```

## Обучение модели

```bash
make train
```

Модель сохранится в `artifacts/split_classifier.pkl`.

## Проверка на тестовом датасете

```bash
make test
```

## Запуск API

Локально:

```bash
make dev
```

В Docker:

```bash
make docker-up
```

API будет доступен на `http://localhost:8000`.

## Эндпоинты

### POST /predict

Запрос:

```json
{
    "itemId": 5001,
    "mcId": 101,
    "mcTitle": "Ремонт квартир и домов под ключ",
    "description": "Делаем ремонт квартир под ключ, а также отдельно выполняем сантехнические и электромонтажные работы."
}
```

Ответ:

```json
{
    "itemId": 5001,
    "detectedMcIds": [101, 102, 103],
    "shouldSplit": true,
    "drafts": [
        {
            "mcId": 102,
            "mcTitle": "Сантехника",
            "text": "Выполняем сантехнические работы отдельно..."
        },
        {
            "mcId": 103,
            "mcTitle": "Электрика",
            "text": "Отдельно выполняем электромонтажные работы..."
        }
    ]
}
```

## Структура проекта

```
avito_rnc/
├── artifacts/            # кэш эмбеддингов, веса модели
├── experiments/          # данные
├── src/
│   ├── api/              # FastAPI (routes, schemas)
│   ├── classification/   # embedder, features, split_classifier
│   ├── data/             # loader, schemas
│   ├── detection/        # keyword_detector
│   ├── generation/       # draft_generator, prompts
│   ├── config.py
│   ├── metrics.py
│   ├── final_pipeline.py
│   └── training.py
├── tests/                # валидация на тестовом датасете
├── Makefile
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```


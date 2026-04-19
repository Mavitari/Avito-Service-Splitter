# Avito RNC — выделение самостоятельных услуг в объявлениях

Проект создан в рамках хакатона **IT Purple Hack** для кейса Авито. Решение заняло **1-ое место и принесло победу.**

В **корне репозитория** лежит пример CSV **`rnc_test_with_predictions.csv`**: колонки `request` (JSON тела `POST /predict`) и `response` (JSON ответа без `itemId`, как в ТЗ). Полное ТЗ — **`Avito_ТЗ.md`**.

По тексту объявления в широкой витрине «Ремонт квартир и домов под ключ» пайплайн выдаёт:

- **`detectedMcIds`** — какие узкие микрокатегории нашлись в описании (плюс витрина, если попала в детект);
- **`shouldSplit`** и набор **`split_mc_ids`** (внутри кода) — нужно ли плодить карточки и какие узкие mc выделить;
- при включённом генераторе — **`drafts[]`** с **`mcId`**, **`mcTitle`**, **`text`** для каждой выбранной узкой mc.

Разметка и словарь фраз — в **`data/`**, обученные веса — в **`artifacts/`**.

---

## Пайплайн (цепочка в коде)

Центральный класс — **`RncPipeline`** (`src/final_pipeline.py`):

```
description
    → KeywordDetector.detect  →  detected_mc_ids
    → candidates = detected \\ {source_mc_id}
    → resolve_split_mc_ids (гейт)  →  split_mc_ids
    → should_split = (len(split_mc_ids) > 0)
    → [если should_split и задан DraftGenerator] generate_all  →  drafts
    → [если log_validation] AtomicityValidator по черновикам
```

### 1. Детекция — `KeywordDetector` (`src/detection/`)

По **`data/rnc_mic_key_phrases.csv`** строится словарь фраз на микрокатегорию. В тексте объявления ищутся вхождения (regex), с правилом **longest match**. Результат — **`detectedMcIds`** (включая исходную витрину, например `101`, если она в списке детекта).

### 2. Гейт сплита — `resolve_split_mc_ids` (`src/split_inference.py`)

На вход: описание, **`candidates`** (узкий детект без **`source_mc_id`**), классификатор пары, голова по строке, полный детект (для признаков головы).

1. **`ShouldSplitHead`** — вероятность «строка хочет сплит» по эмбеддингу описания и скалярам (число кандидатов, длина текста, …).
2. **`SplitClassifier`** — для каждой пары (витрина × кандидат) вероятность «узкая услуга — отдельное предложение».
3. **Два порога гейта** (`SPLIT_GATE_LOW_THRESHOLD`, `SPLIT_GATE_HIGH_THRESHOLD` в **`src/config.py`**):
   - **`p_row ≥ gate_high`** → в сплит попадают **все** `candidates` (уже отсортированы);
   - **`p_row ≤ gate_low`** → **пустой** сплит;
   - **иначе** → остаются кандидаты с **`P(split) ≥`** порога пары (`classifier.pos_threshold` или переопределение).

Если **`candidates`** пуст (в детекте только витрина), сплит невозможен — **`shouldSplit: false`**.

### 3. Генерация черновиков — `DraftGenerator` (`src/generation/`)

Вызывается только при **`should_split`** и непустом **`split_mc_ids`**, если в пайплайн передан генератор (API — да, **`make predict`** по умолчанию — да, с **`--no-llm`** — нет).

- Один запрос к **OpenAI-совместимому** API (`API_KEY`, `BASE_URL`, модель и лимиты токенов в **`src/config.py`**).
- Ответ — JSON «название категории → текст»; разбор с учётом код-блоков, **починка внутренних кавычек** в строках и при необходимости **добор по одной категории** отдельными запросами.
- Промпты — **`src/generation/prompts.py`**.

После генерации при **`log_validation=True`** (сервис API) в лог пишется проверка **`AtomicityValidator`**; в офлайн-скрипте прогноза валидация отключена.

### API и офлайн-прогон

- **`POST /predict`** (`src/api/routes.py`): тело **`ItemRequest`** (`src/data/schemas_api.py`), ответ **`PipelineResponse`** — только **`detectedMcIds`**, **`shouldSplit`**, **`drafts`** (без **`itemId`** в JSON ответа).
- **`make predict`** (`src/predict_rnc_test.py`): читает CSV с колонками **`request`** / **`response`**, для каждой непустой строки **`request`** гоняет тот же **`RncPipeline`**, пишет заполненный **`response`**. Прогресс — **`tqdm`**. Вход/выход по умолчанию задаются в скрипте (каталог **`data/`**); чтобы получить файл в корне, например: **`ARGS="--output rnc_test_with_predictions.csv"`**.

Порядок элементов в **`drafts`** совпадает с порядком **`split_mc_ids`**. Тексты подставляются из объекта **`Draft`**; при сбое парсинга/LLM поле **`text`** может быть пустым для отдельных mc.

---

## Данные и конфигурация

| Путь / модуль | Назначение |
|---------------|------------|
| `data/rnc_dataset_markup.csv` | Разметка объявлений, сплиты train/val/test |
| `data/rnc_mic_key_phrases.csv` | Ключевые фразы для детектора |
| `data/` | Графики обучения, проверочный CSV и вывод по умолчанию для `make predict` (пути в `predict_rnc_test.py`) |
| `rnc_test_with_predictions.csv` | Корень: пример результата (`request` + `response`) |
| `src/config.py` | Пороги гейта, порог пары, пути к артефактам, обучение, **`LLM_*`** |
| `src/data/schemas_api.py` | Pydantic-схемы HTTP: **`ItemRequest`**, **`PipelineResponse`**, **`DraftResponse`** |
| `artifacts/*.pkl`, `embeddings*.npy` | **`split_classifier.pkl`**, **`should_split_head.pkl`**, кэш эмбеддингов |

---

## Установка

```bash
git clone <url-репозитория>
cd avito_rnc
uv sync
```

## Переменные окружения

Для **черновиков** (API и `make predict` без **`--no-llm`**):

```bash
cp .env.example .env
# API_KEY, BASE_URL
```

Для эмбеддера при необходимости: **`EMBED_HF_LOCAL_FILES_ONLY=1`** (модель из кэша Hugging Face).

---

## Обучение

```bash
make train
```

**`src/training/training.py`** обучает **ShouldSplitHead** и **SplitClassifier**, сохраняет **`artifacts/should_split_head.pkl`** и **`artifacts/split_classifier.pkl`**, графики — в **`data/`**.

Сетка порогов гейта на 5-fold (OOF на train∪val, медиана по фолдам):

```bash
make train-cv
```

(**`src/training/train_cv_thresholds.py`**, опционально **`artifacts/cv_thresholds.json`** → перенос порогов в **`SPLIT_*`** в **`config.py`**).

---

## Проверка на размеченном test

```bash
make test
```

**`tests/test_e2e.py`**: переобучение на train/val и оценка на отложенном test (регрессия кода; для сдачи обычно фиксируют **`make train`** и **`artifacts/`**).

---

## Сдача / офлайн-предсказания

1. **`make train`** — актуальные **`artifacts/*.pkl`**.
2. **`make predict`** — тот же пайплайн, что и в API; для текстов в **`drafts`** нужны ключи LLM. Только гейт без LLM: **`ARGS="--no-llm"`**.
3. Без ключей — **`--no-llm`** и при необходимости добор текстов через **`make dev`**.

---

## Запуск API

```bash
make dev
```

**`http://localhost:8002`** (см. **`docker-compose.yml`**).

```bash
make docker-up
```

---

## `POST /predict`

**Запрос:**

```json
{
    "itemId": 5001,
    "mcId": 101,
    "mcTitle": "Ремонт квартир и домов под ключ",
    "description": "Делаем ремонт квартир под ключ, а также отдельно выполняем сантехнические и электромонтажные работы."
}
```

**Ответ** (без **`itemId`**):

```json
{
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

---

## Структура репозитория

```
avito_rnc/
├── artifacts/                 # веса моделей, кэш эмбеддингов
├── data/                        # датасет, словарь фраз, графики, CSV для predict по умолчанию
├── src/
│   ├── api/                     # FastAPI: main.py, routes.py
│   ├── classification/          # Embedder, ShouldSplitHead, SplitClassifier, features
│   ├── data/                    # loader.py, schemas_data.py, schemas_api.py
│   ├── detection/               # KeywordDetector
│   ├── generation/              # DraftGenerator, prompts, AtomicityValidator
│   ├── training/                # training, train_cv_thresholds, metrics, plots, optuna, grid
│   ├── config.py
│   ├── final_pipeline.py        # RncPipeline
│   ├── split_inference.py       # resolve_split_mc_ids
│   └── predict_rnc_test.py      # офлайн CSV → response
├── tests/
├── rnc_test_with_predictions.csv
├── Avito_ТЗ.md
├── Makefile
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── README.md
```

---

## Прочее

```bash
make lint    # ruff check src/
make format  # ruff format src/
```

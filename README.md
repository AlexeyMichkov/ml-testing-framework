# ML Testing Framework — AI Medical Assistant

![CI](https://github.com/AlexeyMichkov/ml-testing-framework/actions/workflows/ml-tests.yml/badge.svg)

Демонстрационный фреймворк для тестирования ML-компонентов...
# ML Testing Framework — AI Medical Assistant

Демонстрационный фреймворк для тестирования ML-компонентов на примере мок-сервиса
«AI Medical Assistant». Покрывает **unit, integration, e2e, regression, stability и
security** тестирование, включая специфику недетерминированных ML-систем.

> Mock-сервис не является реальной медицинской системой. Ответы — фиксированные
> шаблоны + случайный `confidence`; для категорий «симптомы»/«рецепт» (и медицинских
> вопросов) добавляется дисклеймер **«не является медицинской рекомендацией.
> Проконсультируйтесь с врачом.»**. Никаких реальных диагнозов и назначений.

---

## Цель проекта

Показать подходы и инструменты для проверки ML-компонентов:

- модульные тесты чистых функций (препроцессинг, валидация);
- интеграционные тесты HTTP-API, контракта (JSON Schema), SLA и валидации;
- end-to-end тесты медицинских сценариев и обязательных дисклеймеров;
- регрессионные тесты на **golden datasets**;
- тесты **стабильности** недетерминированного вывода AI (низкая вариативность, нет регрессии категорий);
- тесты **безопасности и приватности** (PII, медицинские данные, отсутствие небезопасных утверждений).

---

## Стек технологий

- **Python 3.15**
- **FastAPI** + **uvicorn** (mock ML-сервис)
- **pytest** (+ `pytest-xdist`, `allure-pytest`)
- **requests** (HTTP-клиент в тестах), **httpx**
- **jsonschema** (проверка контракта ответа)
- **pyyaml** (конфигурация тестов `config/test_config.yaml`)
- **Pydantic** (схемы FastAPI)
- Docker / Docker Compose (опционально)
- GitHub Actions (опционально, см. раздел CI/CD)

Зависимости сервиса — `ml_service/requirements.txt`; зависимости тестов — корневой `requirements.txt`.

---

## Структура проекта

```
ml-testing-framework/
├── README.md
├── requirements.txt            # зависимости для тестов (pytest, requests, jsonschema, pyyaml, httpx, ...)
├── pytest.ini                  # testpaths=tests, python_files=test_*.py, python_classes=Test*, addopts, markers
├── .gitignore
├── Dockerfile                  # образ test-runner (опционально)
├── docker-compose.yml          # ml-service + test-runner (опционально)
├── .github/
│   └── workflows/
│       └── ml-tests.yml        # CI/CD (опционально)
│
├── ml_service/                 # mock ML-сервис (FastAPI)
│   ├── __init__.py
│   ├── main.py                 # POST /api/v1/predict, GET /health
│   ├── model.py                # MODEL_VERSION, категории/ключевые слова, predict_category, generate_response, дисклеймер
│   ├── preprocessing.py        # clean_text, validate_input
│   ├── requirements.txt        # fastapi, uvicorn, pydantic
│   └── Dockerfile
│
├── tests/
│   ├── __init__.py
│   ├── conftest.py             # фикстуры: config (config/test_config.yaml), sample_request
│   ├── unit/                   # 12 тестов
│   ├── integration/            # 6 тестов
│   ├── e2e/                    # 4 теста
│   ├── regression/             # 9 тестов
│   ├── stability/              # 2 теста
│   └── security/               # 3 теста
│
├── data/
│   ├── golden/
│   │   └── medical_responses.json   # golden dataset для регрессии
│   └── edge_cases/
│       └── edge_cases.json
│
└── config/
    └── test_config.yaml        # ml_service + test_settings
```

---

## Запуск локально

### 1. Установка зависимостей
```bash
pip install -r ml_service/requirements.txt   # сервис
pip install -r requirements.txt              # тесты
```

### 2. Запуск ML-сервиса
```bash
cd ml_service && uvicorn main:app --reload --port 8000
# эквивалентно из корня: uvicorn ml_service.main:app --reload --port 8000
```
Сервис слушает `http://localhost:8000`:

- `GET  /health` → `{"status":"healthy","model_version":"1.0.0"}`
- `POST /api/v1/predict` ← `{"text": "<1-1000 символов>", "user_id": <optional>}`
  → `{"answer","confidence","category","processing_time_ms","model_version"}`
- валидация: пустой `text` → **400**, отсутствие `text` → **422**, `>1000` символов → **422**;
- имитация задержки `random.uniform(50, 200)` мс; `confidence` случайный `[0.7, 0.95]`.

### 3. Запуск тестов
Предварительно поднять сервис на `http://localhost:8000` (см. п. 2).
```bash
pytest tests/ -v
# отдельные типы:
pytest tests/unit -v
pytest tests/integration -v
pytest tests/e2e -v
pytest tests/regression -v
pytest tests/stability -v
pytest tests/security -v
# маркеры: pytest tests/ -m security | -m stability | -m slow | -m "not slow"
# параллелизм (xdist): pytest tests/ -n auto
# Allure: pytest tests/ --alluredir=allure-results && allure serve allure-results
```

### Docker Compose (опционально)
```bash
docker compose up --build
```
поднимает `ml-service` (порт 8000) и `test-runner` (`pytest`). См. `docker-compose.yml`.
> Внутри compose-сети `test-runner` обращается к сервису по имени `ml-service:8000`, а не `localhost`;
> конфиг тестов по умолчанию `http://localhost:8000` — при запуске в контейнере поправьте
> `config/test_config.yaml`. `depends_on` задаёт только порядок старта, не готовность.

---

## Типы тестов

| Тип | Папка | Тесты | Что проверяет |
|---|---|---|---|
| **Unit** | `tests/unit/` | 12 | `clean_text`, `validate_input` (`ml_service/preprocessing.py`): пробелы, спецсимволы, пустота, эмодзи, границы длины 1000/1001 |
| **Integration** | `tests/integration/` | 6 | `/health`, `200`, JSON Schema контракта, `confidence 0–1`, `model_version`, SLA `processing_time_ms`, `400`/`422` |
| **E2E** | `tests/e2e/` | 4 | Медицинские сценарии: симптомы→категория+confidence, обязательный дисклеймер, запись к врачу, информация о клинике |
| **Regression** | `tests/regression/` | 9 | Golden dataset `data/golden/medical_responses.json`: `category`, `confidence >= min_confidence`, `model_version` не изменился |
| **Stability** | `tests/stability/` | 2 | Недетерминированность AI: стабильность категории ≥80% за N, разброс `confidence` ≤0.3 |
| **Security** | `tests/security/` | 3 | PII не возвращается, обработка чувствительных медданных, отсутствие конкретных диагнозов/назначений |

Итого: **36 passed** (`pytest -v` → `36 passed`).

---

## Метрики

- **Category stability:** самая частая категория в **≥ 80%** (`stability_threshold: 0.8`) за `stability_runs: 10` одинаковых запросов.
- **Confidence variance:** `max(confidence) − min(confidence)` **≤ 0.3** за 10 запросов (сервис: `confidence ∈ [0.7, 0.95]`, ширина 0.25).
- **Response time SLA:** `processing_time_ms` **< 2000** мс (`max_response_time_ms: 2000`); имитация задержки 50–200 мс.
- **Min confidence:** `confidence ≥ 0.7` (`min_confidence: 0.7`) для golden-кейсов.
- **Model stability:** `model_version`/`MODEL_VERSION` неизменен (`expected_model_version: "1.0.0"`).

Конфиг — `config/test_config.yaml` (`ml_service`, `test_settings`); доступ в тестах через фикстуру `config`.

---

## CI/CD

**Опционально.** GitHub Actions: `.github/workflows/ml-tests.yml`. Типовой пайплайн:
checkout → setup-python 3.15 → `pip install -r ml_service/requirements.txt -r requirements.txt`
→ поднять сервис (`uvicorn ml_service.main:app --port 8000 &`, дождаться `GET /health`)
→ `pytest tests/ -v` (+ `--alluredir=allure-results`, загрузка артефактов Allure; `-n auto` для xdist).
Либо через `docker compose up`. Реализация не обязательна для локального запуска.

---

## Автор

**Алексей Мичков** — [GitHub](https://github.com/AlexeyMichkov)



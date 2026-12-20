# Мониторинг модели кредитного риска

Учебный проект по заданию ДЗ4. Он обучает модель на воспроизводимых синтетических данных, создаёт искусственный drift, строит отчёт Evidently, считает метрики качества и fairness по `sex`, а затем публикует F1 в Prometheus.

## Что происходит

1. Генерируется базовая выборка с признаками возраста, дохода, долговой нагрузки и просрочек. `sex` хранится для анализа fairness, но не используется при обучении.
2. Обучается `RandomForestClassifier`.
3. В текущей выборке возраст сдвигается на 5 лет, а доля положительного класса принудительно меняется.
4. Evidently сравнивает базовые и текущие признаки и целевой класс и сохраняет HTML-отчёт.
5. Рассчитывается F1 и срезы по полу, включая разницу долей положительных решений и TPR.
6. FastAPI отдаёт метрики в формате Prometheus. Правило Prometheus поднимает alert, если F1 ниже 0.70.

## Запуск локально

Требуется Python 3.11 или новее.

```powershell
cd ml_monitoring
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m ml_monitoring
```

Скрипт сохранит артефакты в `artifacts/`: отчёт `evidently_drift_report.html`, таблицу `fairness_by_sex.csv`, сводку `metrics.json` и модель `model.joblib`.

В отдельном терминале, с активированным окружением:

```powershell
uvicorn ml_monitoring.api:app --host 0.0.0.0 --port 8000
```

`http://localhost:8000/metrics` - метрики Prometheus    
`http://localhost:8000/health` - статус сервиса.

## Полная демонстрация с Prometheus

```powershell
docker compose up --build
```

После старта доступны:

- Prometheus: `http://localhost:9090`
- Метрики приложения: `http://localhost:8000/metrics`
- Отчёт Evidently: файл `artifacts/evidently_drift_report.html`
- Fairness: файл `artifacts/fairness_by_sex.csv`

В Prometheus можно открыть Graph и запросить `ml_model_f1`. Страница `http://localhost:9090/alerts` показывает состояние правила `ModelF1TooLow`. Prometheus вычисляет alert с задержкой в один интервал проверки (15 секунд).

## Порог алерта

Правило задаётся в `prometheus/alerts.yml`: `ml_model_f1 < 0.70` в течение одной минуты. Порог демонстрационный и задаётся отдельно от расчёта модели.

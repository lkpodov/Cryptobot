# Cryptobot Prediction API

Минимальный отдельный проект без исследовательских команд. Он умеет:

- скачать данные;
- собрать признаки;
- обучить модель;
- сохранить прогноз в JSON;
- отдать внешний JSON по HTTP.

## Почему раньше была другая версия библиотеки

Проблема была не в коде HTTP-слоя, а в старых сохраненных моделях. Они были обучены в другом окружении, что видно по `artifacts/runs/<run_id>/env/pip_freeze.txt`.

Версии в старом артефакте:

- `scikit-learn==1.8.0`
- `pandas==3.0.1`
- `numpy==2.4.3`
- `joblib==1.5.3`

Версии в текущем рабочем окружении, где запускался код:

- `scikit-learn==1.7.1`
- `pandas==2.3.1`
- `numpy==2.3.2`
- `joblib==1.5.1`

Из-за этого старые `joblib`-модели не загружались. В этом минимальном проекте модель обучается заново в текущем окружении, поэтому от старых артефактов он не зависит.

## Быстрый старт

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python cryptobot.py run-all
```

После этого появятся:

- `artifacts/predictions/latest.json`
- `artifacts/predictions/external/latest.json`
- `artifacts/predictions/external/history.jsonl`

## Команды

```bash
python cryptobot.py download
python cryptobot.py features
python cryptobot.py train
python cryptobot.py predict
python cryptobot.py run-all
python cryptobot.py serve --host 127.0.0.1 --port 8000
```

Есть короткий совместимый wrapper:

```bash
python serve.py --host 127.0.0.1 --port 8000
```

## Конфиг

Используется один конфиг без `light/default/heavy` режимов:

- `configs/default.yaml`

По умолчанию он:

- качает только `BTCUSDT` spot с Binance;
- строит только базовые price/TA/volatility признаки;
- обучает только logistic regression;
- не требует старых `artifacts/` для старта.

## HTTP

Эндпоинты:

- `GET /healthz`
- `GET /prediction/latest`

Пример внешнего JSON:

```json
{
  "symbol": "BTC/USDT",
  "timeframe": "1h",
  "generated_at_utc": "2026-03-25T10:00:00Z",
  "predicted_candle_open_utc": "2026-03-25T10:00:00Z",
  "predicted_candle_close_utc": "2026-03-25T11:00:00Z",
  "probabilities": {
    "UP": 0.51,
    "FLAT": 0.0,
    "DOWN": 0.49
  },
  "indicators": []
}
```

## Проверка

```bash
python -m unittest
python cryptobot.py run-all
python cryptobot.py serve --host 127.0.0.1 --port 8000
```

## Docker

Собрать образ:

```bash
docker build -t cryptobot-prediction-api .
```

Запустить HTTP-сервис:

```bash
docker run --rm -p 8000:8000 cryptobot-prediction-api
```

Запустить полную подготовку внутри контейнера:

```bash
docker run --rm cryptobot-prediction-api run-all
```

Если нужно сохранять скачанные данные и артефакты между перезапусками, примонтируй каталоги:

```bash
docker run --rm -p 8000:8000 ^
  -v ${PWD}/data:/app/data ^
  -v ${PWD}/artifacts:/app/artifacts ^
  cryptobot-prediction-api
```

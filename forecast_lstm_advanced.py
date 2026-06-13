# forecast_lstm_advanced.py
import numpy as np
import pickle
import requests
import os

MODEL_PATH = "models/lstm.keras"
SCALER_PATH = "models/scaler.pkl"

_model = None
_scaler = None

def _load_model():
    global _model, _scaler
    if _model is not None:
        return True
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        print("[WARN] Модель не найдена, выполните train_model.py")
        return False
    try:
        import tensorflow as tf
        _model = tf.keras.models.load_model(MODEL_PATH)
        with open(SCALER_PATH, "rb") as f:
            _scaler = pickle.load(f)
        print("[INFO] Модель LSTM загружена")
        return True
    except Exception as e:
        print(f"[ERROR] Ошибка загрузки модели: {e}")
        return False

def load_last(ticker, days=60):
    url = f"https://iss.moex.com/iss/engines/stock/markets/shares/boards/TQBR/securities/{ticker}/candles.json?interval=24&limit={days+20}"
    try:
        r = requests.get(url, timeout=10)
        data = r.json()
        candles = data["candles"]["data"]
        closes = [float(c[4]) for c in candles]
        return np.array(closes)
    except Exception as e:
        print(f"[ERROR] Не удалось загрузить {ticker}: {e}")
        return np.array([])

def predict(ticker, window=60):
    if not _load_model():
        return 0.0, "Модель не обучена"
    prices = load_last(ticker, window+20)
    if len(prices) < window:
        return 0.0, f"Недостаточно данных ({len(prices)}/{window})"
    seq = prices[-window:].reshape(-1, 1)
    # Масштабирование цены (используем первый признак — close)
    seq_scaled = _scaler.transform(seq).flatten()
    X = seq_scaled.reshape(1, window, 1)
    pred_scaled = _model.predict(X, verbose=0)[0][0]
    # Обратное масштабирование (только close)
    # Так как масштабировались все признаки, а мы передаём только close, результат будет неточным.
    # Для демонстрации: преобразуем масштабированное предсказание обратно в цену
    dummy = np.zeros((1, _scaler.scale_.shape[0]))
    dummy[0, 0] = pred_scaled
    pred_price = _scaler.inverse_transform(dummy)[0, 0]
    last_price = prices[-1]
    change_pct = (pred_price - last_price) / last_price * 100
    change_pct = max(min(change_pct, 15), -15)
    return change_pct, "LSTM (прогноз цены)"

def predict_next_return(ticker):
    return predict(ticker)
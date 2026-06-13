# ai_portfolio_forecast.py
# -*- coding: utf-8 -*-

import os
import warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

try:
    from keras.models import Sequential
    from keras.layers import LSTM, Dense, Dropout
    from keras.callbacks import EarlyStopping
    KERAS_OK = True
except Exception:
    KERAS_OK = False

from screens.search import fetch_full_candles

FORECAST_DAYS = 30
CANDLES_LIMIT = 1600
MIN_ROWS = 120  # снижено с 260

RUSSIAN_TICKERS = [
    "SBER", "GAZP", "LKOH", "GMKN", "TATN", "ROSN", "NVTK", "YDEX", "MTSS", "CHMF",
    "PLZL", "ALRS", "SNGS", "SNGSP", "VTBR", "MOEX", "MAGN", "PHOR", "NLMK",
    "TRNFP", "FIVE", "TCSG", "OZON", "ASTR", "SOFL", "HHRU", "WUSH", "RUAL", "AFLT",
    "IRAO", "FEES", "MVID", "SMLT", "BSPB", "LENT", "KMAZ", "BELU", "FLOT", "TGKA",
    "ROST", "SVAV", "UNAC", "VSMO"
]


def _to_float_series(series):
    return pd.to_numeric(series, errors="coerce").astype(float)


def _rsi(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    return 100 - (100 / (1 + rs))


def _prepare_features(df):
    df = df.copy()

    required = ["open", "high", "low", "close", "volume"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"В данных нет колонки {col}")
        df[col] = _to_float_series(df[col])

    df = df.dropna(subset=required)

    df["log_close"] = np.log(df["close"].clip(lower=1e-9))
    df["ret_1"] = df["close"].pct_change(1)
    df["ret_3"] = df["close"].pct_change(3)
    df["ret_7"] = df["close"].pct_change(7)
    df["ret_14"] = df["close"].pct_change(14)
    df["ret_30"] = df["close"].pct_change(30)
    df["log_ret_1"] = df["log_close"].diff(1)

    for p in [7, 14, 30, 60, 120, 180]:
        df[f"sma_{p}"] = df["close"].rolling(p).mean()
        df[f"ema_{p}"] = df["close"].ewm(span=p, adjust=False).mean()
        df[f"close_to_sma_{p}"] = df["close"] / (df[f"sma_{p}"] + 1e-9) - 1

    df["volatility_7"] = df["log_ret_1"].rolling(7).std()
    df["volatility_14"] = df["log_ret_1"].rolling(14).std()
    df["volatility_30"] = df["log_ret_1"].rolling(30).std()

    df["volume_log"] = np.log1p(df["volume"].clip(lower=0))
    df["volume_sma_20"] = df["volume"].rolling(20).mean()
    df["volume_ratio"] = df["volume"] / (df["volume_sma_20"] + 1e-9)

    df["high_low_range"] = (df["high"] - df["low"]) / (df["close"] + 1e-9)
    df["close_open"] = (df["close"] - df["open"]) / (df["open"] + 1e-9)

    df["rsi_14"] = _rsi(df["close"], 14)
    df["rsi_30"] = _rsi(df["close"], 30)

    ema_12 = df["close"].ewm(span=12, adjust=False).mean()
    ema_26 = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"] = ema_12 - ema_26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_diff"] = df["macd"] - df["macd_signal"]

    df["future_close"] = df["close"].shift(-FORECAST_DAYS)
    df["target_return_30"] = df["future_close"] / df["close"] - 1

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()

    return df


def _feature_columns(df):
    exclude = {"begin", "future_close", "target_return_30", "log_close"}
    return [
        col for col in df.columns
        if col not in exclude and np.issubdtype(df[col].dtype, np.number)
    ]


def _fit_fast_ensemble(X_train, y_train):
    models = [
        ("gbr", GradientBoostingRegressor(
            n_estimators=220, learning_rate=0.035,
            max_depth=3, subsample=0.85, random_state=42
        )),
        ("rf", RandomForestRegressor(
            n_estimators=180, max_depth=8,
            min_samples_leaf=4, random_state=42, n_jobs=-1
        )),
        ("extra", ExtraTreesRegressor(
            n_estimators=160, max_depth=8,
            min_samples_leaf=3, random_state=42, n_jobs=-1
        )),
        ("ridge", make_pipeline(StandardScaler(), Ridge(alpha=2.0)))
    ]

    fitted = []
    for name, model in models:
        try:
            model.fit(X_train, y_train)
            fitted.append((name, model))
            print(f"[FORECAST] Модель {name} обучена успешно")
        except Exception as e:
            print(f"[FORECAST] Модель {name} не обучилась: {e}")

    return fitted


def _predict_fast_ensemble(models, x_last):
    preds = []
    for name, model in models:
        try:
            p = float(model.predict(x_last)[0])
            preds.append(p)
            print(f"[FORECAST] {name} предсказал: {p:.4f}")
        except Exception as e:
            print(f"[FORECAST] {name} не смог предсказать: {e}")

    if not preds:
        raise ValueError("Не удалось получить прогноз ансамбля")

    preds = np.clip(np.array(preds, dtype=float), -0.35, 0.35)
    return float(np.mean(preds)), float(np.std(preds))


def _lstm_return_forecast(df, feature_cols):
    if not KERAS_OK:
        print("[FORECAST] Keras недоступен, LSTM пропущен")
        return None

    try:
        lookback = 120
        if len(df) < lookback + 80:
            print(f"[FORECAST] Недостаточно данных для LSTM: {len(df)} строк, нужно {lookback + 80}")
            return None

        work = df[feature_cols + ["target_return_30"]].copy()
        values = work[feature_cols].values.astype(float)
        target = work["target_return_30"].values.astype(float)

        scaler = StandardScaler()
        values_scaled = scaler.fit_transform(values)

        X_seq, y_seq = [], []
        for i in range(lookback, len(values_scaled)):
            X_seq.append(values_scaled[i - lookback:i])
            y_seq.append(target[i])

        X_seq = np.array(X_seq, dtype=np.float32)
        y_seq = np.array(y_seq, dtype=np.float32)

        if len(X_seq) < 80:
            print(f"[FORECAST] Мало последовательностей для LSTM: {len(X_seq)}")
            return None

        print(f"[FORECAST] Обучаю LSTM на {len(X_seq)} последовательностях...")

        model = Sequential([
            LSTM(48, return_sequences=True, input_shape=(X_seq.shape[1], X_seq.shape[2])),
            Dropout(0.20),
            LSTM(24),
            Dropout(0.15),
            Dense(16, activation="relu"),
            Dense(1)
        ])
        model.compile(optimizer="adam", loss="mse")
        model.fit(
            X_seq, y_seq,
            epochs=22, batch_size=16, verbose=0,
            callbacks=[EarlyStopping(monitor="loss", patience=4, restore_best_weights=True)]
        )

        x_last = values_scaled[-lookback:].reshape(1, lookback, len(feature_cols))
        pred = float(model.predict(x_last, verbose=0)[0][0])
        print(f"[FORECAST] LSTM предсказал: {pred:.4f}")
        return float(np.clip(pred, -0.35, 0.35))

    except Exception as e:
        print(f"[FORECAST] Ошибка LSTM: {e}")
        return None


def forecast_ticker(ticker, use_lstm=True):
    ticker = str(ticker).upper().strip()
    print(f"\n[FORECAST] ========== Начинаю прогноз для {ticker} ==========")

    df_raw = fetch_full_candles(ticker, limit=CANDLES_LIMIT, days=900)
    print(f"[FORECAST] {ticker}: загружено {len(df_raw) if df_raw is not None and not df_raw.empty else 0} свечей")

    if df_raw is None or df_raw.empty:
        raise ValueError(f"Не удалось загрузить данные по {ticker}")

    df = _prepare_features(df_raw)
    print(f"[FORECAST] {ticker}: после подготовки признаков осталось {len(df)} строк")

    if len(df) < MIN_ROWS:
        raise ValueError(f"Недостаточно исторических данных по {ticker}: {len(df)} строк (нужно {MIN_ROWS})")

    feature_cols = _feature_columns(df)
    print(f"[FORECAST] {ticker}: признаков для модели: {len(feature_cols)}")

    train = df.iloc[:-1].copy()
    last = df.iloc[[-1]].copy()

    X_train = train[feature_cols].values
    y_train = train["target_return_30"].values
    x_last = last[feature_cols].values

    models = _fit_fast_ensemble(X_train, y_train)
    fast_pred, disagreement = _predict_fast_ensemble(models, x_last)
    print(f"[FORECAST] {ticker}: ансамбль = {fast_pred:.4f}, разброс = {disagreement:.4f}")

    lstm_pred = _lstm_return_forecast(df, feature_cols) if use_lstm else None

    if lstm_pred is not None:
        predicted_return = 0.70 * fast_pred + 0.30 * lstm_pred
        print(f"[FORECAST] {ticker}: финал (ML+LSTM) = {predicted_return:.4f}")
    else:
        predicted_return = fast_pred
        print(f"[FORECAST] {ticker}: финал (только ML) = {predicted_return:.4f}")

    predicted_return = float(np.clip(predicted_return, -0.30, 0.30))

    current_price = float(df["close"].iloc[-1])
    predicted_price = current_price * (1 + predicted_return)

    trend_30 = float(df["ret_30"].iloc[-1])
    rsi = float(df["rsi_14"].iloc[-1])
    vol = float(df["volatility_30"].iloc[-1])

    confidence = 55 + abs(predicted_return) * 140
    confidence -= disagreement * 90
    confidence -= min(max(vol, 0), 0.08) * 220
    confidence = float(np.clip(confidence, 35, 92))

    reason_parts = []
    if predicted_return >= 0.10:
        reason_parts.append("ожидается заметный рост цены")
    elif predicted_return >= 0.05:
        reason_parts.append("есть хороший потенциал роста")
    elif predicted_return > 0:
        reason_parts.append("есть умеренный потенциал роста")
    else:
        reason_parts.append("модель ожидает снижение цены")

    if trend_30 > 0.03:
        reason_parts.append("за последний месяц акция уже двигалась вверх")
    elif trend_30 < -0.03:
        reason_parts.append("за последний месяц акция снижалась")

    if rsi < 35:
        reason_parts.append("цена выглядит низкой относительно недавней динамики")
    elif rsi > 70:
        reason_parts.append("акция может быть перегрета после роста")

    if confidence >= 75:
        reason_parts.append("прогноз выглядит достаточно уверенным")
    elif confidence >= 60:
        reason_parts.append("прогноз выглядит умеренно стабильным")
    else:
        reason_parts.append("прогноз менее уверенный из-за высокой волатильности")

    reason = ". ".join(reason_parts) + "."

    print(f"[FORECAST] {ticker}: текущая={current_price:.2f}, прогноз={predicted_price:.2f}, уверенность={confidence:.1f}%")

    return {
        "ticker": ticker,
        "current_price": current_price,
        "predicted_price": float(predicted_price),
        "predicted_return": predicted_return,
        "change_percent": predicted_return * 100,
        "confidence": confidence,
        "reason": reason
    }


def make_recommendation(change_percent, confidence=50):
    if change_percent >= 5 and confidence >= 55:
        return "Покупать"
    if change_percent <= -3:
        return "Не покупать"
    return "Держать"


def forecast_portfolio_month(portfolio):
    results = []

    if not isinstance(portfolio, list):
        return results

    print(f"\n[FORECAST] Запуск прогноза портфеля, позиций: {len(portfolio)}")

    for item in portfolio:
        if not isinstance(item, dict):
            continue

        ticker = item.get("secid")
        quantity = int(item.get("quantity", 0) or 0)
        buy_price = float(item.get("buy_price", 0) or 0)

        if not ticker or quantity <= 0:
            continue

        try:
            forecast = forecast_ticker(ticker, use_lstm=True)

            current_price = forecast["current_price"]
            predicted_price = forecast["predicted_price"]
            change_percent = forecast["change_percent"]

            invested_value = buy_price * quantity
            current_value = current_price * quantity
            predicted_value = predicted_price * quantity

            results.append({
                "ticker": ticker,
                "quantity": quantity,
                "buy_price": buy_price,
                "current_price": current_price,
                "predicted_price": predicted_price,
                "invested_value": invested_value,
                "current_value": current_value,
                "predicted_value": predicted_value,
                "profit_from_buy": predicted_value - invested_value,
                "profit_from_current": predicted_value - current_value,
                "change_percent": change_percent,
                "confidence": forecast["confidence"],
                "recommendation": make_recommendation(change_percent, forecast["confidence"]),
                "reason": forecast["reason"]
            })
            print(f"[FORECAST] {ticker}: прогноз добавлен в результаты")

        except Exception as e:
            print(f"[FORECAST] {ticker}: ОШИБКА — {e}")
            results.append({
                "ticker": ticker,
                "quantity": quantity,
                "error": str(e)
            })

    print(f"[FORECAST] Портфель: успешно {sum(1 for r in results if not r.get('error'))}, ошибок {sum(1 for r in results if r.get('error'))}")
    return results


def recommend_stocks_to_buy(exclude_tickers=None, top_n=10):
    exclude_tickers = {str(t).upper() for t in (exclude_tickers or set())}

    print(f"\n[FORECAST] Подбор рекомендаций, исключаем: {exclude_tickers}")

    candidates = []

    for ticker in RUSSIAN_TICKERS:
        if ticker in exclude_tickers:
            continue

        try:
            forecast = forecast_ticker(ticker, use_lstm=False)

            if forecast["change_percent"] <= 1.5:
                print(f"[FORECAST] {ticker}: потенциал {forecast['change_percent']:.1f}% — пропускаем")
                continue

            candidates.append(forecast)
            print(f"[FORECAST] {ticker}: добавлен в кандидаты ({forecast['change_percent']:.1f}%)")

        except Exception as e:
            print(f"[FORECAST] {ticker}: пропущен — {e}")
            continue

    candidates.sort(
        key=lambda x: x.get("change_percent", 0) * 0.75 + x.get("confidence", 0) * 0.25,
        reverse=True
    )

    print(f"[FORECAST] Рекомендаций найдено: {len(candidates)}, возвращаем топ {top_n}")
    return candidates[:top_n]


if __name__ == "__main__":
    demo_portfolio = [
        {"secid": "SBER", "quantity": 10, "buy_price": 300},
        {"secid": "GAZP", "quantity": 5, "buy_price": 150},
    ]
    print(forecast_portfolio_month(demo_portfolio))
    print(recommend_stocks_to_buy({"SBER", "GAZP"}))
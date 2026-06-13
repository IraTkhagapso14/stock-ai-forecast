# hf_v25_final_fixed.py
# =======================
# Ранжировщик (LightGBM Ranker) для горизонта 10 дней.
# Признаки – только изменения (momentum) за lookback.
# Портфель – top‑N по сырым скорам.
# Добавлена фильтрация ликвидности (volume > min_volume).

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import pandas_ta as ta
import lightgbm as lgb
from scipy.stats import rankdata
import json
import warnings
from datetime import datetime
warnings.filterwarnings('ignore')

from screens.search import fetch_full_candles

# ======================== КОНФИГУРАЦИЯ ========================
CONFIG = {
    "tickers": [
        "SBER", "GAZP", "LKOH", "GMKN", "TATN", "ROSN", "NVTK", "YDEX", "MTSS", "CHMF",
        "PLZL", "ALRS", "SNGS", "SNGSP", "VTBR", "MOEX", "POLY", "MAGN", "PHOR", "NLMK",
        "TRNFP", "FIVE", "TCSG", "OZON", "ASTR", "SOFL", "HHRU", "WUSH", "RUAL", "AFLT",
        "IRAO", "FEES", "MVID", "FIXP", "QIWI", "SMLT", "RSTI", "ABRD", "BSPB", "LENT",
        "MSTT", "RKKE", "KMAZ", "BELU", "FLOT", "TGKA", "ROST", "SVAV", "UNAC", "VSMO"
    ],
    "lookback": 40,
    "forecast_days": 10,
    "candles_limit": 3000,
    "min_assets_per_day_train": 5,
    "short_allowed": False,
    "leverage_max": 1.0,
    "max_position_pct": 0.20,
    "top_n": 10,
    "n_folds": 5,
    "embargo_days": 5,
    "trade_cost": 0.001,
    "base_slippage": 0.0005,
    "slippage_volume_factor": 0.001,
    "min_valid_frac": 0.3,
    "min_volume_liquidity": 1000,
    "lgb_ranker_params": {
        "n_estimators": 300,
        "learning_rate": 0.015,
        "num_leaves": 32,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.01,
        "reg_lambda": 0.01,
        "random_state": 42,
        "verbose": -1
    },
    "model_dir": "models/hf_v25",
    "log_dir":   "logs/hf_v25"
}

# ======================== 1. ИНДИКАТОРЫ ========================
def get_bb_cols(bbands_df):
    upper = next((c for c in bbands_df.columns if c.startswith('BBU')), None)
    lower = next((c for c in bbands_df.columns if c.startswith('BBL')), None)
    if upper is None or lower is None:
        raise RuntimeError(f"BBU/BBL не найдены: {list(bbands_df.columns)}")
    return upper, lower

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['log_close'] = np.log(df['close'].clip(lower=1e-8))
    df['log_ret_1'] = df['log_close'].diff(1)
    df['log_ret_5'] = df['log_close'].diff(5)
    df['log_ret_10'] = df['log_close'].diff(10)
    df['log_ret_21'] = df['log_close'].diff(21)

    for period in [7, 14, 20, 30, 50, 200]:
        df[f'sma_{period}'] = ta.sma(df['close'], length=period)
        df[f'ema_{period}'] = ta.ema(df['close'], length=period)
        df[f'ratio_sma_{period}'] = df['close'] / (df[f'sma_{period}'] + 1e-8)

    df['rsi_14'] = ta.rsi(df['close'], length=14)
    df['rsi_7'] = ta.rsi(df['close'], length=7)

    macd = ta.macd(df['close'])
    df['macd'] = macd['MACD_12_26_9']
    df['macd_signal'] = macd['MACDs_12_26_9']
    df['macd_diff'] = df['macd'] - df['macd_signal']

    bbands = ta.bbands(df['close'], length=20, std=2)
    bb_up, bb_low = get_bb_cols(bbands)
    df['bb_width'] = (bbands[bb_up] - bbands[bb_low]) / (df['sma_20'] + 1e-8)
    df['bb_position'] = (df['close'] - bbands[bb_low]) / (bbands[bb_up] - bbands[bb_low] + 1e-8)

    stoch = ta.stoch(df['high'], df['low'], df['close'])
    df['stoch_k'] = stoch.iloc[:, 0]
    df['stoch_d'] = stoch.iloc[:, 1]

    df['cci'] = ta.cci(df['high'], df['low'], df['close'], length=20)
    df['williams_r'] = ta.willr(df['high'], df['low'], df['close'], length=14)

    df['volume_log'] = np.log1p(df['volume'].clip(lower=0))
    df['volume_ma10'] = ta.sma(df['volume'], length=10)
    df['volume_ratio'] = df['volume'] / (df['volume_ma10'] + 1e-8)
    obv_raw = ta.obv(df['close'], df['volume'])
    df['obv_diff'] = obv_raw.diff(1)
    df['obv_ratio'] = obv_raw / (obv_raw.expanding().mean() + 1e-8)

    df['vol_5'] = df['log_ret_1'].rolling(5).std()
    df['vol_21'] = df['log_ret_1'].rolling(21).std()
    df['vol_ratio'] = df['vol_5'] / (df['vol_21'] + 1e-8)
    df['atr'] = ta.atr(df['high'], df['low'], df['close'], length=14)
    df['atr_pct'] = df['atr'] / (df['close'] + 1e-8)

    adx_df = ta.adx(df['high'], df['low'], df['close'], length=14)
    df['adx'] = adx_df['ADX_14']
    df['plus_di'] = adx_df['DMP_14']
    df['minus_di'] = adx_df['DMN_14']
    df['di_diff'] = df['plus_di'] - df['minus_di']

    hl = df['high'] - df['low'] + 1e-8
    df['high_low_ratio'] = df['high'] / (df['low'] + 1e-8)
    df['close_open_ratio'] = df['close'] / (df['open'] + 1e-8)
    df['upper_shadow'] = (df['high'] - df[['close', 'open']].max(axis=1)) / hl
    df['lower_shadow'] = (df[['close', 'open']].min(axis=1) - df['low']) / hl

    return df

def load_ticker_data(tickers, lookback, forecast_days, limit):
    data = {}
    for ticker in tickers:
        try:
            df = fetch_full_candles(ticker, limit=limit)
        except Exception as e:
            print(f"  {ticker}: ошибка загрузки — {e}")
            continue
        if df.empty or len(df) < lookback + forecast_days + 50:
            continue
        df = add_indicators(df)
        if df.empty:
            continue
        df.set_index('begin', inplace=True)
        df.sort_index(inplace=True)
        data[ticker] = df
    print(f"   Загружено {len(data)} тикеров")
    return data

# ======================== 2. КАЛЕНДАРЬ ========================
def build_union_calendar(data_dict: dict):
    all_dates = set()
    for df in data_dict.values():
        all_dates.update(df.index)
    calendar = sorted(all_dates)
    tickers = sorted(data_dict.keys())
    price_dict = {}
    volume_dict = {}
    for ticker in tickers:
        price_dict[ticker] = data_dict[ticker]['close'].reindex(calendar)
        volume_dict[ticker] = data_dict[ticker]['volume'].reindex(calendar).fillna(0)
    print(f"   Календарь (union): {len(calendar)} дней, тикеров: {len(tickers)}")
    return calendar, price_dict, volume_dict, tickers

# ======================== 3. ПАНЕЛЬ (ТОЛЬКО ИЗМЕНЕНИЯ) ========================
def build_panel_simple(data_dict, calendar, price_dict, volume_dict, tickers,
                       lookback, forecast_days, min_valid_frac, min_assets, min_volume):
    n_cal = len(calendar)
    sample_df = next(iter(data_dict.values()))
    exclude = {'open', 'high', 'low', 'close', 'volume', 'log_close'}
    base_feature_cols = [c for c in sample_df.columns if c not in exclude and np.issubdtype(sample_df[c].dtype, np.number)]
    n_feat = len(base_feature_cols)

    X_all = np.full((len(tickers), n_cal, n_feat), np.nan, dtype=np.float32)
    ticker_to_idx = {t: i for i, t in enumerate(tickers)}
    for ti, ticker in enumerate(tickers):
        df = data_dict[ticker]
        feat_arrays = {}
        for col in base_feature_cols:
            feat_arrays[col] = df[col].reindex(calendar).values
        for ci in range(lookback, n_cal):
            window_indices = list(range(ci - lookback, ci))
            feats = []
            ok = True
            for col in base_feature_cols:
                col_vals = feat_arrays[col][window_indices]
                valid_mask = ~np.isnan(col_vals)
                valid_frac = valid_mask.mean()
                if valid_frac < min_valid_frac:
                    ok = False
                    break
                vals_valid = col_vals[valid_mask]
                if len(vals_valid) > 1:
                    change = (vals_valid[-1] - vals_valid[0]) / lookback
                else:
                    change = 0.0
                feats.append(change)
            if ok:
                X_all[ti, ci, :] = feats

    X_days = []
    y_days = []
    raw_returns_days = []
    tickers_list_days = []
    panel_dates = []

    for ci in range(lookback, n_cal - forecast_days):
        current_date = calendar[ci]
        future_date = calendar[ci + forecast_days]

        X_list = []
        raw_list = []
        ticker_list = []

        for ti, ticker in enumerate(tickers):
            if np.isnan(price_dict[ticker].iloc[ci]):
                continue
            if volume_dict[ticker].iloc[ci] < min_volume:
                continue
            feats = X_all[ti, ci, :]
            if np.isnan(feats).any():
                continue
            p0 = price_dict[ticker].iloc[ci]
            p1 = price_dict[ticker].iloc[ci + forecast_days]
            if np.isnan(p0) or np.isnan(p1) or p0 <= 0 or p1 <= 0:
                continue
            ret = np.log(p1 / p0)
            X_list.append(feats)
            raw_list.append(ret)
            ticker_list.append(ticker)

        if len(X_list) < min_assets:
            continue

        X_arr = np.array(X_list, dtype=np.float32)
        raw_arr = np.array(raw_list, dtype=np.float32)

        mean_feat = np.nanmean(X_arr, axis=0)
        std_feat = np.nanstd(X_arr, axis=0) + 1e-8
        X_norm = (X_arr - mean_feat) / std_feat

        y_rank = rankdata(raw_arr, method='dense') - 1
        y_rank = y_rank.astype(np.int32)

        X_days.append(X_norm)
        y_days.append(y_rank)
        raw_returns_days.append(raw_arr)
        tickers_list_days.append(ticker_list)
        panel_dates.append(current_date)

    print(f"   Дней в панели: {len(X_days)}")
    return {
        'X_days': X_days,
        'y_days': y_days,
        'raw_returns': raw_returns_days,
        'tickers_list': tickers_list_days,
        'panel_dates': panel_dates,
        'tickers': tickers,
        'n_features': n_feat,
    }

# ======================== 4. PURGED K-FOLD ========================
class PurgedKFold:
    def __init__(self, n_splits=5, horizon=10, embargo=5):
        self.n_splits = n_splits
        self.horizon = horizon
        self.embargo = embargo
    def split(self, n: int):
        fold_size = n // self.n_splits
        for i in range(self.n_splits):
            val_start = i * fold_size
            val_end = n if i == self.n_splits-1 else (i+1)*fold_size
            train_end = val_start - (self.horizon + self.embargo)
            if train_end <= 0:
                continue
            yield list(range(train_end)), list(range(val_start, val_end))

# ======================== 5. ОБУЧЕНИЕ РАНЖИРОВЩИКА ========================
def train_ranker(X_train_days, y_train_days, X_val_days, y_val_days, params):
    X_flat = np.vstack(X_train_days)
    y_flat = np.concatenate(y_train_days)
    group = np.array([len(d) for d in X_train_days])
    X_val_flat = np.vstack(X_val_days)
    y_val_flat = np.concatenate(y_val_days)
    group_val = np.array([len(d) for d in X_val_days])

    model = lgb.LGBMRanker(
        objective='lambdarank',
        metric='ndcg',
        boosting_type='gbdt',
        num_leaves=params['num_leaves'],
        learning_rate=params['learning_rate'],
        n_estimators=params['n_estimators'],
        subsample=params['subsample'],
        colsample_bytree=params['colsample_bytree'],
        reg_alpha=params['reg_alpha'],
        reg_lambda=params['reg_lambda'],
        random_state=params['random_state'],
        verbose=-1,
    )
    model.fit(
        X_flat, y_flat,
        group=group,
        eval_set=[(X_val_flat, y_val_flat)],
        eval_group=[group_val.tolist()],
        eval_metric=['ndcg@5', 'ndcg@10'],
        callbacks=[lgb.early_stopping(stopping_rounds=20), lgb.log_evaluation(0)]
    )
    return model

# ======================== 6. БЭКТЕСТ ПОРТФЕЛЯ ========================
def backtest_rank_portfolio(predictions_scores, panel, price_dict, volume_dict, calendar, tickers,
                            top_n, max_position_pct, leverage_max,
                            trade_cost, base_slippage, slippage_volume_factor, min_volume):
    n_cal = len(calendar)
    ticker_to_idx = {t: i for i, t in enumerate(tickers)}
    panel_dates = panel['panel_dates']
    tickers_list = panel['tickers_list']
    date_to_cal_idx = {d: i for i, d in enumerate(calendar)}

    n_tickers = len(tickers)
    daily_weights = np.zeros((n_cal, n_tickers), dtype=np.float32)
    cost_array = np.zeros(n_cal, dtype=np.float32)
    current_w = np.zeros(n_tickers, dtype=np.float32)
    avg_volume = {t: volume_dict[t].mean() for t in tickers}

    for pi, panel_date in enumerate(panel_dates):
        ci = date_to_cal_idx[panel_date]
        scores = predictions_scores[pi]
        present = tickers_list[pi]

        valid = []
        for i, t in enumerate(present):
            if volume_dict[t].iloc[ci] >= min_volume:
                valid.append(i)
        if len(valid) == 0:
            continue
        scores = scores[valid]
        present = [present[i] for i in valid]

        if top_n is None or top_n > len(present):
            num_select = max(1, int(len(present) * 0.2))
        else:
            num_select = min(top_n, len(present))
        sorted_idx = np.argsort(scores)[::-1]
        selected = sorted_idx[:num_select]

        new_weights_local = np.zeros(len(present))
        new_weights_local[selected] = 1.0 / len(selected)

        if max_position_pct is not None and 1.0 / len(selected) > max_position_pct:
            new_weights_local = np.minimum(new_weights_local, max_position_pct)
            new_weights_local = new_weights_local / (new_weights_local.sum() + 1e-12)

        new_w_global = np.zeros(n_tickers, dtype=np.float32)
        for t, w in zip(present, new_weights_local):
            new_w_global[ticker_to_idx[t]] = w

        if not CONFIG['short_allowed']:
            new_w_global = np.clip(new_w_global, 0, None)
        total_pos = np.sum(np.abs(new_w_global))
        if total_pos > leverage_max:
            new_w_global = new_w_global / total_pos * leverage_max

        turnover = float(np.sum(np.abs(new_w_global - current_w)) / 2.0)
        slippage_extra = 0.0
        changed = np.where(new_w_global != current_w)[0]
        for ti in changed:
            ticker = tickers[ti]
            vol_today = volume_dict[ticker].iloc[ci] if ci < len(volume_dict[ticker]) else 0
            avg_vol = avg_volume[ticker]
            if avg_vol > 0:
                volume_ratio = vol_today / avg_vol
                slippage_extra += slippage_volume_factor * np.sqrt(volume_ratio)
        slippage = base_slippage + min(slippage_extra, 0.003)
        cost = turnover * (trade_cost + slippage)
        cost_array[ci] = cost

        next_pi = pi + 1
        next_ci = date_to_cal_idx[panel_dates[next_pi]] if next_pi < len(panel_dates) else n_cal
        for d in range(ci, next_ci):
            daily_weights[d] = new_w_global
        current_w = new_w_global.copy()

    equity = [1.0]
    for ci in range(1, n_cal):
        eq = equity[-1] * (1.0 - cost_array[ci])
        w = daily_weights[ci]
        p1 = np.array([price_dict[t].iloc[ci] for t in tickers], dtype=np.float32)
        p0 = np.array([price_dict[t].iloc[ci-1] for t in tickers], dtype=np.float32)
        mask = (~np.isnan(p1)) & (~np.isnan(p0)) & (p0 > 0) & (w > 0)
        if mask.any():
            ret_day = float(np.sum(w[mask] * (p1[mask] / p0[mask] - 1)))
            eq *= (1.0 + ret_day)
        equity.append(eq)

    equity = np.array(equity, dtype=np.float64)
    daily_returns = np.diff(equity) / (equity[:-1] + 1e-12)
    return equity, daily_returns

def calculate_metrics(daily_returns, equity):
    if len(daily_returns) < 2:
        return {}
    mu = float(np.mean(daily_returns))
    sigma = float(np.std(daily_returns)) + 1e-9
    sharpe = mu / sigma * np.sqrt(252)
    down = float(np.std(daily_returns[daily_returns < 0])) + 1e-9
    sortino = mu / down * np.sqrt(252)
    peak = np.maximum.accumulate(equity)
    max_dd = float(np.min((equity - peak) / peak))
    total = float(equity[-1] - 1)
    years = len(equity) / 252.0
    annual = float((1 + total) ** (1 / years) - 1) if years > 0 else 0.0
    calmar = annual / (abs(max_dd) + 1e-9)
    win = float(np.mean(daily_returns > 0))
    return {
        'sharpe': sharpe,
        'sortino': sortino,
        'calmar': calmar,
        'max_drawdown': max_dd,
        'win_rate': win,
        'total_return': total,
        'annual_return': annual,
        'num_days': len(equity)
    }

def build_forecast_table(scores_list, panel, price_dict, volume_dict, calendar, tickers, min_volume):
    results = []
    date_to_idx = {d: i for i, d in enumerate(calendar)}
    for pi, panel_date in enumerate(panel['panel_dates']):
        ci = date_to_idx[panel_date]
        scores = scores_list[pi]
        present = panel['tickers_list'][pi]
        valid_idx = [i for i, t in enumerate(present) if volume_dict[t].iloc[ci] >= min_volume]
        if not valid_idx:
            continue
        scores = scores[valid_idx]
        present = [present[i] for i in valid_idx]
        percentiles = 100 * rankdata(scores, method='dense') / len(scores)
        for i, ticker in enumerate(present):
            current_price = price_dict[ticker].iloc[ci]
            if np.isnan(current_price) or current_price <= 0:
                continue
            results.append({
                "date": panel_date,
                "ticker": ticker,
                "current_price": float(current_price),
                "score": float(scores[i]),
                "percentile": float(percentiles[i]),
            })
    return pd.DataFrame(results)

def main():
    os.makedirs(CONFIG['model_dir'], exist_ok=True)
    os.makedirs(CONFIG['log_dir'], exist_ok=True)

    print("1. Загрузка данных...")
    data_dict = load_ticker_data(
        CONFIG['tickers'], CONFIG['lookback'],
        CONFIG['forecast_days'], CONFIG['candles_limit']
    )
    if len(data_dict) < CONFIG['min_assets_per_day_train']:
        raise RuntimeError("Недостаточно тикеров")

    print("2. Календарь (union)...")
    calendar, price_dict, volume_dict, tickers = build_union_calendar(data_dict)

    print("3. Построение упрощённой панели (только изменение)...")
    panel = build_panel_simple(
        data_dict, calendar, price_dict, volume_dict, tickers,
        CONFIG['lookback'], CONFIG['forecast_days'],
        CONFIG['min_valid_frac'], CONFIG['min_assets_per_day_train'],
        CONFIG['min_volume_liquidity']
    )
    n_days = len(panel['X_days'])
    if n_days < 50:
        raise RuntimeError("Слишком мало дней в панели")

    print("4. Purged walk-forward (LGBMRanker)...")
    cv = PurgedKFold(
        n_splits=CONFIG['n_folds'],
        horizon=CONFIG['forecast_days'],
        embargo=CONFIG['embargo_days']
    )
    predictions_scores = [None] * n_days

    for fold_i, (train_idx, val_idx) in enumerate(cv.split(n_days)):
        X_tr = [panel['X_days'][i] for i in train_idx]
        y_tr = [panel['y_days'][i] for i in train_idx]
        X_vl = [panel['X_days'][i] for i in val_idx]
        y_vl = [panel['y_days'][i] for i in val_idx]
        if not X_tr or not X_vl:
            continue

        model = train_ranker(X_tr, y_tr, X_vl, y_vl, CONFIG['lgb_ranker_params'])
        for gi in val_idx:
            X_day = panel['X_days'][gi]
            scores = model.predict(X_day)
            predictions_scores[gi] = scores
        print(f"   Fold {fold_i+1}: train={len(train_idx)}, val={len(val_idx)}")

    for i in range(n_days):
        if predictions_scores[i] is None:
            predictions_scores[i] = np.zeros(len(panel['X_days'][i]))

    import joblib
    joblib.dump(model, os.path.join(CONFIG['model_dir'], 'ranker.pkl'))
    print(f"Модель сохранена в {CONFIG['model_dir']}")

    print("5. Таблица прогнозов (перцентиль)...")
    forecast_df = build_forecast_table(predictions_scores, panel, price_dict, volume_dict, calendar, tickers, CONFIG['min_volume_liquidity'])
    if not forecast_df.empty:
        forecast_sorted = forecast_df.sort_values("percentile", ascending=False)
        print("\n🏆 TOP-20 АКЦИЙ ПО ПРОГНОЗУ РОСТА (10 дней):")
        print(forecast_sorted[["date", "ticker", "current_price", "score", "percentile"]].head(20).to_string(index=False))
        forecast_csv_path = os.path.join(CONFIG['model_dir'], "forecast.csv")
        forecast_df.to_csv(forecast_csv_path, index=False)
        print(f"Таблица прогнозов сохранена: {forecast_csv_path}")
    else:
        print("Нет данных для таблицы прогнозов.")

    print("6. Бэктест портфеля (top‑N по сырым скорам)...")
    equity, daily_returns = backtest_rank_portfolio(
        predictions_scores, panel, price_dict, volume_dict, calendar, tickers,
        top_n=CONFIG['top_n'],
        max_position_pct=CONFIG['max_position_pct'],
        leverage_max=CONFIG['leverage_max'],
        trade_cost=CONFIG['trade_cost'],
        base_slippage=CONFIG['base_slippage'],
        slippage_volume_factor=CONFIG['slippage_volume_factor'],
        min_volume=CONFIG['min_volume_liquidity']
    )
    metrics = calculate_metrics(daily_returns, equity)

    with open(os.path.join(CONFIG['model_dir'], 'results.json'), 'w') as f:
        json.dump({'metrics': metrics, 'equity': equity.tolist()}, f, indent=2)

    print("\n" + "=" * 60)
    print("HF v25 – RANKER (10d horizon, simple momentum, liquidity filter)")
    print("=" * 60)
    for k, v in metrics.items():
        if isinstance(v, float):
            fmt = f"{v:.2%}" if any(x in k for x in ['return', 'rate', 'drawdown']) else f"{v:.3f}"
            print(f"  {k:<28} {fmt}")
        else:
            print(f"  {k:<28} {v}")
    print("=" * 60)

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.figure(figsize=(12,5))
        plt.plot(equity, label='Equity curve (v25)')
        plt.title('HF v25 – 10‑day ranking strategy')
        plt.xlabel('Trading day')
        plt.ylabel('Capital')
        plt.grid(True)
        plt.legend()
        plt.savefig(os.path.join(CONFIG['log_dir'], 'equity_v25.png'), dpi=100)
        plt.close()
        print("График сохранён.")
    except Exception as e:
        print(f"График не сохранён: {e}")

if __name__ == "__main__":
    main()
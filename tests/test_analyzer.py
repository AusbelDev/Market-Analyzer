from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analyzer import (
    MarketAnalyzer,
    StrategyConfig,
    calculate_position_size,
    format_currency,
    format_dual_currency,
    to_usd_and_mxn,
)
from watchlist import DEFAULT_WATCHLIST, load_watchlist, save_watchlist


def _make_synthetic_ohlcv(
    n: int = 320,
    base_price: float = 100.0,
    trend_per_bar: float = 0.08,
    cycle_amp: float = 12.0,
    cycle_period: float = 45.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Create deterministic synthetic OHLCV data with controllable cycles and trend."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    t = np.arange(n, dtype=float)
    close = base_price + trend_per_bar * t + cycle_amp * np.sin(2.0 * np.pi * t / cycle_period)
    close = np.maximum(close, 5.0)
    noise = rng.normal(0.0, 0.4, size=n)
    close = np.maximum(close + noise, 5.0)

    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) + np.abs(rng.normal(1.0, 0.3, size=n))
    low = np.maximum(np.minimum(open_, close) - np.abs(rng.normal(1.0, 0.3, size=n)), 1.0)
    volume = rng.integers(100_000, 300_000, size=n).astype(float)

    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=idx,
    )


def _make_controlled_indicator_df(
    *,
    close: float = 100.0,
    open_: float = 99.0,
    rsi: float = 50.0,
    macd_prev: float = 0.0,
    macd_sig_prev: float = 0.0,
    macd_curr: float = 0.0,
    macd_sig_curr: float = 0.0,
    bb_lower: float = 90.0,
    bb_upper: float = 110.0,
    sma_50: float = 98.0,
    sma_200: float = 95.0,
    ema_20: float = 99.0,
    atr: float = 2.0,
    adx: float = 20.0,
    volume: float = 100_000.0,
    vol_sma_20: float = 100_000.0,
) -> pd.DataFrame:
    """Build a 40-row DataFrame with explicitly controlled indicator values on the last two rows."""
    n = 40
    idx = pd.date_range("2025-01-01", periods=n, freq="B")
    df = pd.DataFrame(
        {
            "Open": np.full(n, 100.0),
            "High": np.full(n, 102.0),
            "Low": np.full(n, 98.0),
            "Close": np.full(n, 100.0),
            "Volume": np.full(n, vol_sma_20),
            "RSI": np.full(n, 50.0),
            "MACD": np.full(n, macd_prev),
            "MACD_SIGNAL": np.full(n, macd_sig_prev),
            "MACD_HIST": np.zeros(n),
            "SMA_50": np.full(n, sma_50),
            "SMA_200": np.full(n, sma_200),
            "EMA_20": np.full(n, ema_20),
            "BB_LOWER": np.full(n, bb_lower),
            "BB_MID": np.full(n, 100.0),
            "BB_UPPER": np.full(n, bb_upper),
            "ATR": np.full(n, atr),
            "ADX": np.full(n, adx),
            "Vol_SMA_20": np.full(n, vol_sma_20),
        },
        index=idx,
    )
    df.iloc[-1, df.columns.get_loc("Open")] = open_
    df.iloc[-1, df.columns.get_loc("Close")] = close
    df.iloc[-1, df.columns.get_loc("High")] = max(open_, close) + 1.0
    df.iloc[-1, df.columns.get_loc("Low")] = min(open_, close) - 1.0
    df.iloc[-1, df.columns.get_loc("Volume")] = volume
    df.iloc[-1, df.columns.get_loc("RSI")] = rsi
    df.iloc[-1, df.columns.get_loc("MACD")] = macd_curr
    df.iloc[-1, df.columns.get_loc("MACD_SIGNAL")] = macd_sig_curr
    df.iloc[-1, df.columns.get_loc("MACD_HIST")] = macd_curr - macd_sig_curr
    return df


def test_calculate_indicators_normalizes_all_columns() -> None:
    analyzer = MarketAnalyzer()
    df = _make_synthetic_ohlcv(n=300)
    enriched = analyzer.calculate_indicators(df)

    for col in MarketAnalyzer.STANDARD_INDICATOR_COLS:
        assert col in enriched.columns, f"Missing normalized column: {col}"
        assert enriched[col].notna().any(), f"Column {col} was entirely NaN"


def test_calculate_indicators_short_dataframe_is_safe() -> None:
    analyzer = MarketAnalyzer()
    df = _make_synthetic_ohlcv(n=10)
    enriched = analyzer.calculate_indicators(df)

    for col in MarketAnalyzer.STANDARD_INDICATOR_COLS:
        assert col in enriched.columns


def test_get_latest_signal_insufficient_data_no_key_error() -> None:
    analyzer = MarketAnalyzer()

    empty_sig = analyzer.get_latest_signal(pd.DataFrame())
    assert empty_sig.is_valid is False
    assert empty_sig.signal == "Neutral"
    assert empty_sig.current_price is None

    short_df = analyzer.calculate_indicators(_make_synthetic_ohlcv(n=20))
    short_sig = analyzer.get_latest_signal(short_df)
    assert short_sig.is_valid is False
    assert short_sig.signal == "Neutral"
    assert short_sig.current_price is not None
    assert short_sig.error is not None


def test_nan_sma_200_does_not_penalize_as_downtrend() -> None:
    analyzer = MarketAnalyzer()
    df_nan = _make_controlled_indicator_df(sma_200=float("nan"), sma_50=float("nan"), ema_20=float("nan"))
    sig = analyzer.get_latest_signal(df_nan)

    assert sig.is_valid is True
    assert sig.trend == "N/A"
    assert sig.score == pytest.approx(0.0)


def test_volume_confirmation_is_direction_aware() -> None:
    analyzer = MarketAnalyzer()
    common = dict(
        rsi=50.0,
        sma_200=float("nan"),
        sma_50=float("nan"),
        ema_20=float("nan"),
        volume=200_000.0,
        vol_sma_20=100_000.0,
    )

    bullish_df = _make_controlled_indicator_df(open_=99.0, close=102.0, **common)
    bearish_df = _make_controlled_indicator_df(open_=102.0, close=99.0, **common)

    bull_sig = analyzer.get_latest_signal(bullish_df)
    bear_sig = analyzer.get_latest_signal(bearish_df)

    assert bull_sig.score == pytest.approx(0.5)
    assert bear_sig.score == pytest.approx(-0.5)
    assert any("bullish" in r.lower() for r in bull_sig.reasons)
    assert any("bearish" in r.lower() for r in bear_sig.reasons)


def test_stop_loss_and_take_profit_respect_signal_direction() -> None:
    analyzer = MarketAnalyzer(StrategyConfig(sl_atr_mult=2.0, tp_atr_mult=3.0))

    # Strong Buy setup
    buy_df = _make_controlled_indicator_df(
        open_=98.0,
        close=100.0,
        rsi=22.0,
        macd_prev=-0.5,
        macd_sig_prev=0.0,
        macd_curr=0.5,
        macd_sig_curr=0.0,
        bb_lower=101.0,
        sma_200=90.0,
        atr=2.0,
    )
    buy_sig = analyzer.get_latest_signal(buy_df)
    assert buy_sig.signal in ("Buy", "Strong Buy")
    assert buy_sig.risk_direction == "Long"
    assert buy_sig.stop_loss == pytest.approx(96.0)
    assert buy_sig.take_profit == pytest.approx(106.0)

    # Strong Sell setup
    sell_df = _make_controlled_indicator_df(
        open_=102.0,
        close=100.0,
        rsi=82.0,
        macd_prev=0.5,
        macd_sig_prev=0.0,
        macd_curr=-0.5,
        macd_sig_curr=0.0,
        bb_upper=99.0,
        sma_200=110.0,
        sma_50=105.0,
        ema_20=103.0,
        atr=2.0,
    )
    sell_sig = analyzer.get_latest_signal(sell_df)
    assert sell_sig.signal in ("Sell", "Strong Sell")
    assert sell_sig.risk_direction == "Short"
    assert sell_sig.stop_loss == pytest.approx(104.0)
    assert sell_sig.take_profit == pytest.approx(94.0)


def test_position_sizing_calculation_and_account_cap() -> None:
    # Standard case: $10,000 account, 1% risk ($100), $2 stop distance -> 50 shares ($5,000 position)
    sizing = calculate_position_size(price=100.0, stop_loss=98.0, account_size=10_000.0, risk_pct=1.0)
    assert sizing is not None
    assert sizing.risk_amount == pytest.approx(100.0)
    assert sizing.risk_per_share == pytest.approx(2.0)
    assert sizing.suggested_shares == pytest.approx(50.0)
    assert sizing.position_value == pytest.approx(5_000.0)
    assert sizing.capped_by_account is False

    # Tight stop that would exceed account buying power gets capped at 100% of account
    capped = calculate_position_size(price=100.0, stop_loss=99.9, account_size=1_000.0, risk_pct=5.0)
    assert capped is not None
    assert capped.capped_by_account is True
    assert capped.suggested_shares == pytest.approx(10.0)
    assert capped.position_value == pytest.approx(1_000.0)


def test_format_currency_symbols() -> None:
    assert format_currency(1234.5, "USD") == "$1,234.50"
    assert format_currency(99.1, "MXN") == "MX$99.10"
    assert format_currency(50.0, "EUR") == "€50.00"
    assert format_currency(10.0, "XYZ") == "XYZ 10.00"
    assert format_currency(None, "USD") == "N/A"
    assert format_currency(float("nan"), "USD") == "N/A"


def test_dual_currency_usd_and_mxn_formatting() -> None:
    # USD native asset -> "$199.00 USD ($3,980.00 MXN)"
    assert format_dual_currency(199.0, currency="USD", usd_to_mxn=20.0) == "$199.00 USD ($3,980.00 MXN)"

    # MXN native asset (e.g. IVVPESO.MX) -> converts to USD and preserves MXN
    assert format_dual_currency(200.0, currency="MXN", usd_to_mxn=20.0) == "$10.00 USD ($200.00 MXN)"

    # Third currency (e.g. EUR) using native_to_usd
    assert (
        format_dual_currency(100.0, currency="EUR", usd_to_mxn=20.0, native_to_usd=1.1)
        == "$110.00 USD ($2,200.00 MXN)"
    )

    # Signed PnL & compact market cap
    assert format_dual_currency(12.5, currency="USD", usd_to_mxn=20.0, signed=True) == "+$12.50 USD (+$250.00 MXN)"
    assert format_dual_currency(-12.5, currency="USD", usd_to_mxn=20.0, signed=True) == "-$12.50 USD (-$250.00 MXN)"
    assert (
        format_dual_currency(1.5e12, currency="USD", usd_to_mxn=20.0, compact=True)
        == "$1.50T USD ($30.00T MXN)"
    )

    # Graceful fallback when FX rate is unavailable
    assert format_dual_currency(199.0, currency="USD", usd_to_mxn=None) == "$199.00 USD"
    assert format_dual_currency(200.0, currency="MXN", usd_to_mxn=None) == "$200.00 MXN"
    assert to_usd_and_mxn(None, currency="USD", usd_to_mxn=20.0) == (None, None)


def test_backtest_unified_engine_metrics_and_costs() -> None:
    analyzer = MarketAnalyzer()
    df = analyzer.calculate_indicators(_make_synthetic_ohlcv(n=420, cycle_amp=16.0, cycle_period=40.0))

    res_no_cost = analyzer.backtest_strategy(
        df,
        initial_capital=10_000.0,
        commission_pct=0.0,
        slippage_pct=0.0,
        use_stop_loss_take_profit=True,
        execute_next_open=True,
    )
    res_with_cost = analyzer.backtest_strategy(
        df,
        initial_capital=10_000.0,
        commission_pct=0.002,
        slippage_pct=0.001,
        use_stop_loss_take_profit=True,
        execute_next_open=True,
    )

    assert res_no_cost.error is None
    assert isinstance(res_no_cost.equity_curve.index, pd.DatetimeIndex)
    assert set(["Strategy", "BuyHold", "Drawdown"]).issubset(res_no_cost.equity_curve.columns)
    assert res_no_cost.closed_trades_count >= 1
    assert res_no_cost.max_drawdown <= 0.0
    assert 0.0 <= res_no_cost.exposure_pct <= 100.0
    assert math.isfinite(res_no_cost.sharpe_ratio)
    assert res_with_cost.final_equity < res_no_cost.final_equity


def test_backtest_triggers_stop_loss_and_take_profit() -> None:
    analyzer = MarketAnalyzer(StrategyConfig(sl_atr_mult=2.0, tp_atr_mult=3.0))

    # Build a 65-row neutral frame, inject a Buy signal on bar 52, then trigger SL on bar 54
    n = 65
    idx = pd.date_range("2025-01-01", periods=n, freq="B")
    base = pd.DataFrame(
        {
            "Open": np.full(n, 100.0),
            "High": np.full(n, 101.0),
            "Low": np.full(n, 99.0),
            "Close": np.full(n, 100.0),
            "Volume": np.full(n, 100_000.0),
            "RSI": np.full(n, 50.0),
            "MACD": np.zeros(n),
            "MACD_SIGNAL": np.zeros(n),
            "MACD_HIST": np.zeros(n),
            "SMA_50": np.full(n, 100.0),
            "SMA_200": np.full(n, 95.0),
            "EMA_20": np.full(n, 100.0),
            "BB_LOWER": np.full(n, 95.0),
            "BB_MID": np.full(n, 100.0),
            "BB_UPPER": np.full(n, 105.0),
            "ATR": np.full(n, 2.0),
            "ADX": np.full(n, 20.0),
            "Vol_SMA_20": np.full(n, 100_000.0),
        },
        index=idx,
    )

    # Bar 51 triggers Buy (RSI oversold + below BB_LOWER + above SMA_200) -> fills on Bar 52 Open (100.0)
    # SL = 100 - 2*2 = 96, TP = 100 + 3*2 = 106
    sl_df = base.copy()
    sl_df.iloc[51, sl_df.columns.get_loc("RSI")] = 20.0
    sl_df.iloc[51, sl_df.columns.get_loc("BB_LOWER")] = 101.0
    sl_df.iloc[53, sl_df.columns.get_loc("Low")] = 94.0  # Breaches SL = 96

    sl_res = analyzer.backtest_strategy(sl_df, commission_pct=0.0, slippage_pct=0.0, use_stop_loss_take_profit=True)
    assert sl_res.closed_trades_count == 1
    assert sl_res.trades[0].exit_reason == "Stop Loss"
    assert sl_res.trades[0].exit_price == pytest.approx(96.0)

    tp_df = base.copy()
    tp_df.iloc[51, tp_df.columns.get_loc("RSI")] = 20.0
    tp_df.iloc[51, tp_df.columns.get_loc("BB_LOWER")] = 101.0
    tp_df.iloc[53, tp_df.columns.get_loc("High")] = 108.0  # Breaches TP = 106

    tp_res = analyzer.backtest_strategy(tp_df, commission_pct=0.0, slippage_pct=0.0, use_stop_loss_take_profit=True)
    assert tp_res.closed_trades_count == 1
    assert tp_res.trades[0].exit_reason == "Take Profit"
    assert tp_res.trades[0].exit_price == pytest.approx(106.0)

    # Open position scenario (no SL/TP hit, no Sell signal)
    open_df = base.copy()
    open_df.iloc[51, open_df.columns.get_loc("RSI")] = 20.0
    open_df.iloc[51, open_df.columns.get_loc("BB_LOWER")] = 101.0
    open_res = analyzer.backtest_strategy(open_df, commission_pct=0.0, slippage_pct=0.0, use_stop_loss_take_profit=True)
    assert open_res.closed_trades_count == 0
    assert open_res.open_positions_count == 1
    assert open_res.trades[0].is_open is True


def test_watchlist_persistence_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "watchlist.json"
    # Missing file falls back to defaults
    assert load_watchlist(path) == DEFAULT_WATCHLIST

    custom = {"Apple": "AAPL", "Ethereum": "ETH-USD"}
    save_watchlist(custom, path)
    assert load_watchlist(path) == custom

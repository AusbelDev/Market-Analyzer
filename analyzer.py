from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
import pandas_ta as ta
import yfinance as yf

logger = logging.getLogger(__name__)

CURRENCY_SYMBOLS: dict[str, str] = {
    "USD": "$",
    "MXN": "MX$",
    "EUR": "€",
    "GBP": "£",
    "JPY": "¥",
    "CAD": "C$",
    "AUD": "A$",
    "CHF": "CHF ",
    "BRL": "R$",
    "INR": "₹",
}


def _format_scaled(value: float, decimals: int = 2, compact: bool = False, signed: bool = False) -> str:
    sign = "+" if signed and value > 0 else ("-" if value < 0 else "")
    abs_val = abs(value)
    if compact:
        if abs_val >= 1e12:
            return f"{sign}${abs_val / 1e12:,.{decimals}f}T"
        if abs_val >= 1e9:
            return f"{sign}${abs_val / 1e9:,.{decimals}f}B"
        if abs_val >= 1e6:
            return f"{sign}${abs_val / 1e6:,.{decimals}f}M"
    return f"{sign}${abs_val:,.{decimals}f}"


def format_currency(value: float | None, currency: str = "USD", decimals: int = 2) -> str:
    """Format a monetary value with the appropriate currency symbol/code."""
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return "N/A"
    code = (currency or "USD").upper()
    prefix = CURRENCY_SYMBOLS.get(code, f"{code} ")
    return f"{prefix}{value:,.{decimals}f}"


def to_usd_and_mxn(
    value: float | None,
    currency: str = "USD",
    usd_to_mxn: float | None = None,
    native_to_usd: float | None = None,
) -> tuple[float | None, float | None]:
    """Convert a monetary value from its native currency into (USD, MXN)."""
    if not _is_valid_number(value):
        return None, None

    amount = float(value)  # type: ignore[arg-type]
    code = (currency or "USD").upper()
    valid_fx = usd_to_mxn if (usd_to_mxn is not None and _is_valid_number(usd_to_mxn) and usd_to_mxn > 0) else None

    if code == "USD":
        usd_val: float | None = amount
        mxn_val: float | None = amount * valid_fx if valid_fx is not None else None
    elif code == "MXN":
        mxn_val = amount
        usd_val = amount / valid_fx if valid_fx is not None else None
    else:
        valid_native = (
            native_to_usd
            if (native_to_usd is not None and _is_valid_number(native_to_usd) and native_to_usd > 0)
            else None
        )
        usd_val = amount * valid_native if valid_native is not None else None
        mxn_val = usd_val * valid_fx if (usd_val is not None and valid_fx is not None) else None

    return usd_val, mxn_val


def format_dual_parts(
    value: float | None,
    currency: str = "USD",
    usd_to_mxn: float | None = None,
    native_to_usd: float | None = None,
    decimals: int = 2,
    compact: bool = False,
    signed: bool = False,
) -> tuple[str, str | None]:
    """
    Format a value into (primary_usd_str, secondary_mxn_str), e.g. ('$199.00 USD', '$3,949.40 MXN').
    Falls back cleanly to the native currency if FX rates are unavailable.
    """
    if not _is_valid_number(value):
        return "N/A", None

    usd_val, mxn_val = to_usd_and_mxn(value, currency=currency, usd_to_mxn=usd_to_mxn, native_to_usd=native_to_usd)
    usd_str = f"{_format_scaled(usd_val, decimals=decimals, compact=compact, signed=signed)} USD" if usd_val is not None else None
    mxn_str = f"{_format_scaled(mxn_val, decimals=decimals, compact=compact, signed=signed)} MXN" if mxn_val is not None else None

    if usd_str is not None and mxn_str is not None:
        return usd_str, mxn_str
    if usd_str is not None:
        return usd_str, None
    if mxn_str is not None:
        return mxn_str, None

    code = (currency or "USD").upper()
    return f"{_format_scaled(float(value), decimals=decimals, compact=compact, signed=signed)} {code}", None  # type: ignore[arg-type]


def format_dual_currency(
    value: float | None,
    currency: str = "USD",
    usd_to_mxn: float | None = None,
    native_to_usd: float | None = None,
    decimals: int = 2,
    compact: bool = False,
    signed: bool = False,
) -> str:
    """Format a monetary value in both USD and MXN, e.g. '$199.00 USD ($3,949.40 MXN)'."""
    primary, secondary = format_dual_parts(
        value,
        currency=currency,
        usd_to_mxn=usd_to_mxn,
        native_to_usd=native_to_usd,
        decimals=decimals,
        compact=compact,
        signed=signed,
    )
    if secondary is not None:
        return f"{primary} ({secondary})"
    return primary


class MarketDataError(Exception):
    """Base exception for market data retrieval failures."""


class TickerNotFoundError(MarketDataError):
    """Raised when a ticker returns no historical price data."""


class DataFetchError(MarketDataError):
    """Raised when fetching data fails due to network, API, or rate-limit errors."""


@dataclass(frozen=True)
class StrategyConfig:
    """Configurable indicator, signal, and risk management parameters."""

    rsi_period: int = 14
    rsi_oversold: float = 30.0
    rsi_overbought: float = 70.0
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    sma_short: int = 50
    sma_long: int = 200
    ema_fast: int = 20
    bb_length: int = 20
    bb_std: float = 2.0
    atr_period: int = 14
    adx_period: int = 14
    adx_trend_threshold: float = 25.0
    volume_sma_period: int = 20
    volume_spike_mult: float = 1.2
    sl_atr_mult: float = 2.0
    tp_atr_mult: float = 3.0
    strong_buy_threshold: float = 3.0
    buy_threshold: float = 1.5
    sell_threshold: float = -1.5
    strong_sell_threshold: float = -3.0

    @property
    def max_possible_score(self) -> float:
        # Max single-bar score:
        # Ranging regime: (RSI 2 + BB 1) * 1.25 + (MACD 2 + SMA200 1 + Cross 1 + EMA/SMA 0.5) * 0.75 + Vol 0.5 = 7.625
        # Trending regime: (MACD 2 + SMA200 1 + Cross 1 + EMA/SMA 0.5) * 1.25 + (RSI 2 + BB 1) * 0.75 + Vol 0.5 = 8.375
        return 8.5


@dataclass(frozen=True)
class AssetMetadata:
    """Descriptive and currency metadata for a market ticker."""

    symbol: str
    name: str
    currency: str = "USD"
    exchange: str | None = None
    asset_type: str | None = None
    sector: str | None = None
    market_cap: float | None = None
    fifty_two_week_high: float | None = None
    fifty_two_week_low: float | None = None
    is_crypto: bool = False


@dataclass(frozen=True)
class PositionSizing:
    """Risk-based position sizing recommendation."""

    account_size: float
    risk_pct: float
    risk_amount: float
    risk_per_share: float
    suggested_shares: float
    position_value: float
    capped_by_account: bool = False


@dataclass(frozen=True)
class SignalResult:
    """Structured output for a trading signal analysis."""

    signal: Literal["Strong Buy", "Buy", "Hold", "Sell", "Strong Sell", "Neutral"]
    score: float
    max_possible_score: float
    rsi: float | None
    adx: float | None
    regime: Literal["Trending", "Ranging", "Unknown"]
    trend: Literal["Uptrend", "Downtrend", "N/A"]
    reasons: list[str]
    current_price: float | None
    previous_close: float | None
    price_change: float | None
    pct_change: float | None
    stop_loss: float | None
    take_profit: float | None
    volatility_atr: float | None
    risk_direction: Literal["Long", "Short"]
    as_of: pd.Timestamp | None = None
    is_valid: bool = True
    error: str | None = None


@dataclass(frozen=True)
class Trade:
    """Individual simulated trade recorded by the backtester."""

    entry_date: pd.Timestamp
    entry_price: float
    exit_date: pd.Timestamp | None
    exit_price: float | None
    shares: float
    pnl: float
    return_pct: float
    exit_reason: str
    is_open: bool = False


@dataclass
class BacktestResult:
    """Comprehensive performance summary from a historical strategy simulation."""

    initial_capital: float
    final_equity: float
    total_return: float
    buy_hold_return: float
    closed_trades_count: int
    open_positions_count: int
    win_rate: float
    max_drawdown: float
    sharpe_ratio: float
    sortino_ratio: float
    profit_factor: float | None
    avg_win_pct: float
    avg_loss_pct: float
    exposure_pct: float
    equity_curve: pd.DataFrame = field(default_factory=pd.DataFrame)
    trades: list[Trade] = field(default_factory=list)
    error: str | None = None


def _is_valid_number(value: object) -> bool:
    if value is None:
        return False
    try:
        return not pd.isna(value) and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _find_prefixed_column(df: pd.DataFrame, prefix: str) -> str | None:
    """Locate the first column matching a pandas-ta prefix regardless of suffix version."""
    for col in df.columns:
        if str(col).startswith(prefix):
            return str(col)
    return None


def _is_crypto_symbol(symbol: str, quote_type: str | None = None) -> bool:
    if quote_type and quote_type.upper() == "CRYPTOCURRENCY":
        return True
    upper = symbol.upper()
    return any(upper.endswith(suffix) for suffix in ("-USD", "-EUR", "-GBP", "-USDT", "-BTC", "-ETH"))


def calculate_position_size(
    price: float | None,
    stop_loss: float | None,
    account_size: float,
    risk_pct: float,
) -> PositionSizing | None:
    """Compute risk-managed position size given entry price, stop loss, account size, and risk %."""
    if not (_is_valid_number(price) and _is_valid_number(stop_loss)):
        return None
    if price is None or stop_loss is None or price <= 0 or account_size <= 0 or risk_pct <= 0:
        return None

    risk_per_share = abs(price - stop_loss)
    if risk_per_share <= 0:
        return None

    risk_amount = account_size * (risk_pct / 100.0)
    raw_shares = risk_amount / risk_per_share
    max_affordable_shares = account_size / price
    capped = raw_shares > max_affordable_shares
    suggested_shares = min(raw_shares, max_affordable_shares)
    position_value = suggested_shares * price

    return PositionSizing(
        account_size=account_size,
        risk_pct=risk_pct,
        risk_amount=risk_amount,
        risk_per_share=risk_per_share,
        suggested_shares=suggested_shares,
        position_value=position_value,
        capped_by_account=capped,
    )


class MarketAnalyzer:
    """Core engine for fetching market data, computing technical indicators, generating signals, and backtesting."""

    STANDARD_INDICATOR_COLS = (
        "RSI",
        "MACD",
        "MACD_SIGNAL",
        "MACD_HIST",
        "SMA_50",
        "SMA_200",
        "EMA_20",
        "BB_LOWER",
        "BB_MID",
        "BB_UPPER",
        "ATR",
        "ADX",
        "Vol_SMA_20",
    )

    def __init__(self, config: StrategyConfig | None = None):
        self.config = config or StrategyConfig()

    def get_data(
        self,
        ticker: str,
        period: str = "2y",
        interval: str = "1d",
        raise_on_error: bool = False,
    ) -> pd.DataFrame:
        """Fetch historical OHLCV market data for a ticker from Yahoo Finance."""
        clean_ticker = ticker.strip().upper()
        if not clean_ticker:
            if raise_on_error:
                raise TickerNotFoundError("Ticker symbol cannot be empty.")
            return pd.DataFrame()

        try:
            ticker_obj = yf.Ticker(clean_ticker)
            df = ticker_obj.history(period=period, interval=interval)
        except Exception as exc:
            logger.exception("Failed to fetch market data for %s (%s, %s)", clean_ticker, period, interval)
            if raise_on_error:
                raise DataFetchError(f"Network or API error fetching {clean_ticker}: {exc}") from exc
            return pd.DataFrame()

        if df is None or df.empty:
            logger.warning("No data returned for ticker %s (%s, %s)", clean_ticker, period, interval)
            if raise_on_error:
                raise TickerNotFoundError(
                    f"No data found for '{clean_ticker}'. Verify the symbol and timeframe."
                )
            return pd.DataFrame()

        df = df.copy()
        df.index = pd.to_datetime(df.index)
        if getattr(df.index, "tz", None) is not None:
            df.index = df.index.tz_localize(None)
        df = df[~df.index.duplicated(keep="last")].sort_index()
        df = df.dropna(subset=["Open", "High", "Low", "Close"])
        return df

    def get_fx_rate(self, from_currency: str, to_currency: str) -> float | None:
        """Fetch live FX rate (1 unit of `from_currency` expressed in `to_currency`) from Yahoo Finance."""
        src = (from_currency or "USD").strip().upper()
        dst = (to_currency or "USD").strip().upper()
        if src == dst:
            return 1.0

        def _lookup_pair(pair: str) -> float | None:
            try:
                ticker_obj = yf.Ticker(pair)
                fast_info = getattr(ticker_obj, "fast_info", None)
                if fast_info is not None:
                    last = fast_info.get("lastPrice")
                    if _is_valid_number(last) and float(last) > 0:
                        return float(last)
                hist = ticker_obj.history(period="5d")
                if hist is not None and not hist.empty and "Close" in hist.columns:
                    closes = hist["Close"].dropna()
                    if not closes.empty and _is_valid_number(closes.iloc[-1]) and float(closes.iloc[-1]) > 0:
                        return float(closes.iloc[-1])
            except Exception:
                logger.debug("FX lookup failed for %s", pair)
            return None

        direct = _lookup_pair(f"{src}{dst}=X")
        if direct is not None:
            return direct

        inverse = _lookup_pair(f"{dst}{src}=X")
        if inverse is not None and inverse > 0:
            return 1.0 / inverse

        logger.warning("Could not fetch FX rate for %s -> %s", src, dst)
        return None

    def get_metadata(self, ticker: str) -> AssetMetadata:
        """Fetch display name, currency, exchange, sector, and 52-week stats for a ticker."""
        clean_ticker = ticker.strip().upper()
        currency = "USD"
        name = clean_ticker
        exchange = None
        asset_type = None
        sector = None
        market_cap = None
        high_52w = None
        low_52w = None

        try:
            ticker_obj = yf.Ticker(clean_ticker)
            fast_info = getattr(ticker_obj, "fast_info", None)
            if fast_info is not None:
                currency = fast_info.get("currency") or currency
                exchange = fast_info.get("exchange")
                market_cap = fast_info.get("marketCap")
                high_52w = fast_info.get("yearHigh")
                low_52w = fast_info.get("yearLow")

            info = {}
            try:
                info = ticker_obj.info or {}
            except Exception:
                logger.debug("Could not retrieve full info dict for %s", clean_ticker)

            if info:
                name = info.get("shortName") or info.get("longName") or name
                currency = info.get("currency") or currency
                exchange = info.get("exchange") or exchange
                asset_type = info.get("quoteType")
                sector = info.get("sector") or info.get("category")
                market_cap = market_cap or info.get("marketCap")
                high_52w = high_52w or info.get("fiftyTwoWeekHigh")
                low_52w = low_52w or info.get("fiftyTwoWeekLow")
        except Exception:
            logger.warning("Failed to retrieve metadata for %s; using fallback defaults", clean_ticker)

        return AssetMetadata(
            symbol=clean_ticker,
            name=name,
            currency=str(currency).upper(),
            exchange=exchange,
            asset_type=asset_type,
            sector=sector,
            market_cap=float(market_cap) if _is_valid_number(market_cap) else None,
            fifty_two_week_high=float(high_52w) if _is_valid_number(high_52w) else None,
            fifty_two_week_low=float(low_52w) if _is_valid_number(low_52w) else None,
            is_crypto=_is_crypto_symbol(clean_ticker, asset_type),
        )

    def calculate_indicators(
        self,
        df: pd.DataFrame,
        config: StrategyConfig | None = None,
    ) -> pd.DataFrame:
        """
        Calculate technical indicators and normalize column names to stable internal names:
        RSI, MACD, MACD_SIGNAL, MACD_HIST, SMA_50, SMA_200, EMA_20,
        BB_LOWER, BB_MID, BB_UPPER, ATR, ADX, Vol_SMA_20.
        """
        if df.empty:
            return df.copy()

        cfg = config or self.config
        result = df.copy()

        # Initialize all expected indicator columns with NaN so downstream access is always safe.
        for col in self.STANDARD_INDICATOR_COLS:
            result[col] = np.nan

        close = result["Close"].astype(float)
        high = result["High"].astype(float)
        low = result["Low"].astype(float)
        volume = result["Volume"].astype(float) if "Volume" in result.columns else pd.Series(0.0, index=result.index)

        # 1. RSI
        rsi = ta.rsi(close, length=cfg.rsi_period)
        if rsi is not None:
            result["RSI"] = rsi

        # 2. MACD
        macd = ta.macd(close, fast=cfg.macd_fast, slow=cfg.macd_slow, signal=cfg.macd_signal)
        if macd is not None and not macd.empty:
            macd_col = _find_prefixed_column(macd, "MACD_")
            sig_col = _find_prefixed_column(macd, "MACDs_")
            hist_col = _find_prefixed_column(macd, "MACDh_")
            if macd_col:
                result["MACD"] = macd[macd_col]
            if sig_col:
                result["MACD_SIGNAL"] = macd[sig_col]
            if hist_col:
                result["MACD_HIST"] = macd[hist_col]

        # 3. Moving Averages
        sma_50 = ta.sma(close, length=cfg.sma_short)
        if sma_50 is not None:
            result["SMA_50"] = sma_50

        sma_200 = ta.sma(close, length=cfg.sma_long)
        if sma_200 is not None:
            result["SMA_200"] = sma_200

        ema_20 = ta.ema(close, length=cfg.ema_fast)
        if ema_20 is not None:
            result["EMA_20"] = ema_20

        # 4. Bollinger Bands (normalized regardless of pandas-ta suffix format)
        bbands = ta.bbands(close, length=cfg.bb_length, std=cfg.bb_std)
        if bbands is not None and not bbands.empty:
            lower_col = _find_prefixed_column(bbands, "BBL_")
            mid_col = _find_prefixed_column(bbands, "BBM_")
            upper_col = _find_prefixed_column(bbands, "BBU_")
            if lower_col:
                result["BB_LOWER"] = bbands[lower_col]
            if mid_col:
                result["BB_MID"] = bbands[mid_col]
            if upper_col:
                result["BB_UPPER"] = bbands[upper_col]

        # 5. ATR (Average True Range)
        atr = ta.atr(high, low, close, length=cfg.atr_period)
        if atr is not None:
            result["ATR"] = atr

        # 6. ADX (Average Directional Index for Trending vs Ranging regime)
        adx = ta.adx(high, low, close, length=cfg.adx_period)
        if adx is not None and not adx.empty:
            adx_col = _find_prefixed_column(adx, "ADX_")
            if adx_col:
                result["ADX"] = adx[adx_col]

        # 7. Volume SMA
        vol_sma = ta.sma(volume, length=cfg.volume_sma_period)
        if vol_sma is not None:
            result["Vol_SMA_20"] = vol_sma

        return result

    def _evaluate_bar(
        self,
        df: pd.DataFrame,
        idx: int,
        config: StrategyConfig | None = None,
    ) -> SignalResult:
        """Evaluate the multi-factor scoring model at a specific bar index."""
        cfg = config or self.config
        curr = df.iloc[idx]
        prev = df.iloc[idx - 1]

        price = float(curr["Close"])
        prev_close = float(prev["Close"])
        price_change = price - prev_close
        pct_change = (price_change / prev_close * 100.0) if prev_close != 0 else 0.0
        as_of = df.index[idx] if isinstance(df.index, pd.DatetimeIndex) else None

        rsi = float(curr["RSI"]) if _is_valid_number(curr.get("RSI")) else None
        adx = float(curr["ADX"]) if _is_valid_number(curr.get("ADX")) else None
        atr = float(curr["ATR"]) if _is_valid_number(curr.get("ATR")) else None
        sma_50 = float(curr["SMA_50"]) if _is_valid_number(curr.get("SMA_50")) else None
        sma_200 = float(curr["SMA_200"]) if _is_valid_number(curr.get("SMA_200")) else None
        ema_20 = float(curr["EMA_20"]) if _is_valid_number(curr.get("EMA_20")) else None
        prev_sma_50 = float(prev["SMA_50"]) if _is_valid_number(prev.get("SMA_50")) else None
        prev_sma_200 = float(prev["SMA_200"]) if _is_valid_number(prev.get("SMA_200")) else None

        # Regime weights from ADX
        if adx is None:
            regime: Literal["Trending", "Ranging", "Unknown"] = "Unknown"
            trend_weight = 1.0
            mr_weight = 1.0
        elif adx >= cfg.adx_trend_threshold:
            regime = "Trending"
            trend_weight = 1.25
            mr_weight = 0.75
        else:
            regime = "Ranging"
            trend_weight = 0.75
            mr_weight = 1.25

        score = 0.0
        reasons: list[str] = []

        # 1. RSI (Mean-reversion)
        if rsi is not None:
            if rsi < cfg.rsi_oversold:
                pts = 2.0 * mr_weight
                score += pts
                reasons.append(f"RSI Oversold ({rsi:.1f} < {cfg.rsi_oversold:.0f}) [+{pts:.2f}]")
            elif rsi > cfg.rsi_overbought:
                pts = 2.0 * mr_weight
                score -= pts
                reasons.append(f"RSI Overbought ({rsi:.1f} > {cfg.rsi_overbought:.0f}) [-{pts:.2f}]")

        # 2. MACD Crossover (Trend/Momentum)
        if (
            _is_valid_number(prev.get("MACD"))
            and _is_valid_number(prev.get("MACD_SIGNAL"))
            and _is_valid_number(curr.get("MACD"))
            and _is_valid_number(curr.get("MACD_SIGNAL"))
        ):
            macd_bullish = (prev["MACD"] <= prev["MACD_SIGNAL"]) and (curr["MACD"] > curr["MACD_SIGNAL"])
            macd_bearish = (prev["MACD"] >= prev["MACD_SIGNAL"]) and (curr["MACD"] < curr["MACD_SIGNAL"])
            if macd_bullish:
                pts = 2.0 * trend_weight
                score += pts
                reasons.append(f"MACD Bullish Crossover [+{pts:.2f}]")
            elif macd_bearish:
                pts = 2.0 * trend_weight
                score -= pts
                reasons.append(f"MACD Bearish Crossover [-{pts:.2f}]")

        # 3. Bollinger Bands (Mean-reversion)
        if _is_valid_number(curr.get("BB_LOWER")) and price <= float(curr["BB_LOWER"]):
            pts = 1.0 * mr_weight
            score += pts
            reasons.append(f"Price at/below Lower Bollinger Band [+{pts:.2f}]")
        elif _is_valid_number(curr.get("BB_UPPER")) and price >= float(curr["BB_UPPER"]):
            pts = 1.0 * mr_weight
            score -= pts
            reasons.append(f"Price at/above Upper Bollinger Band [-{pts:.2f}]")

        # 4. Long-term Trend (SMA 200) — only scored when SMA 200 is valid (no NaN penalty)
        trend: Literal["Uptrend", "Downtrend", "N/A"] = "N/A"
        if sma_200 is not None:
            pts = 1.0 * trend_weight
            if price > sma_200:
                trend = "Uptrend"
                score += pts
                reasons.append(f"Price above SMA {cfg.sma_long} (Long-term Uptrend) [+{pts:.2f}]")
            else:
                trend = "Downtrend"
                score -= pts
                reasons.append(f"Price below SMA {cfg.sma_long} (Long-term Downtrend) [-{pts:.2f}]")

        # 5. Moving Average Alignment (Golden/Death Cross + EMA 20 vs SMA 50)
        if (
            sma_50 is not None
            and sma_200 is not None
            and prev_sma_50 is not None
            and prev_sma_200 is not None
        ):
            if prev_sma_50 <= prev_sma_200 and sma_50 > sma_200:
                pts = 1.0 * trend_weight
                score += pts
                reasons.append(f"Golden Cross (SMA {cfg.sma_short} crossed above SMA {cfg.sma_long}) [+{pts:.2f}]")
            elif prev_sma_50 >= prev_sma_200 and sma_50 < sma_200:
                pts = 1.0 * trend_weight
                score -= pts
                reasons.append(f"Death Cross (SMA {cfg.sma_short} crossed below SMA {cfg.sma_long}) [-{pts:.2f}]")

        if ema_20 is not None and sma_50 is not None:
            pts = 0.5 * trend_weight
            if ema_20 > sma_50 and price > ema_20:
                score += pts
                reasons.append(f"Short-term bullish alignment (Price > EMA {cfg.ema_fast} > SMA {cfg.sma_short}) [+{pts:.2f}]")
            elif ema_20 < sma_50 and price < ema_20:
                score -= pts
                reasons.append(f"Short-term bearish alignment (Price < EMA {cfg.ema_fast} < SMA {cfg.sma_short}) [-{pts:.2f}]")

        # 6. Direction-Aware Volume Confirmation
        vol = float(curr["Volume"]) if _is_valid_number(curr.get("Volume")) else None
        vol_ma = float(curr["Vol_SMA_20"]) if _is_valid_number(curr.get("Vol_SMA_20")) else None
        open_price = float(curr["Open"]) if _is_valid_number(curr.get("Open")) else price
        if vol is not None and vol_ma is not None and vol_ma > 0 and vol > (vol_ma * cfg.volume_spike_mult):
            if price > open_price or (price == open_price and price_change > 0):
                score += 0.5
                reasons.append("High Volume confirming bullish candle [+0.50]")
            elif price < open_price or (price == open_price and price_change < 0):
                score -= 0.5
                reasons.append("High Volume confirming bearish candle [-0.50]")

        # Classify signal from total score
        score = round(score, 2)
        if score >= cfg.strong_buy_threshold:
            signal: Literal["Strong Buy", "Buy", "Hold", "Sell", "Strong Sell", "Neutral"] = "Strong Buy"
        elif score >= cfg.buy_threshold:
            signal = "Buy"
        elif score <= cfg.strong_sell_threshold:
            signal = "Strong Sell"
        elif score <= cfg.sell_threshold:
            signal = "Sell"
        else:
            signal = "Hold"

        # Direction-aware Risk Management levels (ATR)
        risk_direction: Literal["Long", "Short"] = "Short" if signal in ("Sell", "Strong Sell") else "Long"
        stop_loss: float | None = None
        take_profit: float | None = None
        if atr is not None and atr > 0:
            if risk_direction == "Long":
                stop_loss = max(0.0, price - (cfg.sl_atr_mult * atr))
                take_profit = price + (cfg.tp_atr_mult * atr)
            else:
                stop_loss = price + (cfg.sl_atr_mult * atr)
                take_profit = max(0.0, price - (cfg.tp_atr_mult * atr))

        return SignalResult(
            signal=signal,
            score=score,
            max_possible_score=cfg.max_possible_score,
            rsi=rsi,
            adx=adx,
            regime=regime,
            trend=trend,
            reasons=reasons,
            current_price=price,
            previous_close=prev_close,
            price_change=price_change,
            pct_change=pct_change,
            stop_loss=stop_loss,
            take_profit=take_profit,
            volatility_atr=atr,
            risk_direction=risk_direction,
            as_of=as_of,
            is_valid=True,
            error=None,
        )

    def get_latest_signal(
        self,
        df: pd.DataFrame,
        config: StrategyConfig | None = None,
    ) -> SignalResult:
        """Analyze the latest bar and return a fully populated SignalResult."""
        cfg = config or self.config
        if df.empty or len(df) < 2:
            return SignalResult(
                signal="Neutral",
                score=0.0,
                max_possible_score=cfg.max_possible_score,
                rsi=None,
                adx=None,
                regime="Unknown",
                trend="N/A",
                reasons=["Insufficient historical data to compute indicators."],
                current_price=float(df["Close"].iloc[-1]) if not df.empty else None,
                previous_close=None,
                price_change=None,
                pct_change=None,
                stop_loss=None,
                take_profit=None,
                volatility_atr=None,
                risk_direction="Long",
                as_of=df.index[-1] if (not df.empty and isinstance(df.index, pd.DatetimeIndex)) else None,
                is_valid=False,
                error="Insufficient data (need at least 35 candles for reliable indicators).",
            )

        required_cols = ("RSI", "MACD", "MACD_SIGNAL", "BB_LOWER", "BB_UPPER", "ATR")
        if not all(col in df.columns for col in required_cols):
            df = self.calculate_indicators(df, config=cfg)

        if len(df) < 35 or not (_is_valid_number(df["RSI"].iloc[-1]) and _is_valid_number(df["MACD"].iloc[-1])):
            price = float(df["Close"].iloc[-1])
            prev_close = float(df["Close"].iloc[-2])
            price_change = price - prev_close
            pct_change = (price_change / prev_close * 100.0) if prev_close != 0 else 0.0
            return SignalResult(
                signal="Neutral",
                score=0.0,
                max_possible_score=cfg.max_possible_score,
                rsi=float(df["RSI"].iloc[-1]) if _is_valid_number(df["RSI"].iloc[-1]) else None,
                adx=float(df["ADX"].iloc[-1]) if "ADX" in df.columns and _is_valid_number(df["ADX"].iloc[-1]) else None,
                regime="Unknown",
                trend="N/A",
                reasons=["Insufficient warm-up candles for RSI/MACD calculation."],
                current_price=price,
                previous_close=prev_close,
                price_change=price_change,
                pct_change=pct_change,
                stop_loss=None,
                take_profit=None,
                volatility_atr=float(df["ATR"].iloc[-1]) if _is_valid_number(df["ATR"].iloc[-1]) else None,
                risk_direction="Long",
                as_of=df.index[-1] if isinstance(df.index, pd.DatetimeIndex) else None,
                is_valid=False,
                error="Insufficient warm-up data for full technical analysis.",
            )

        return self._evaluate_bar(df, len(df) - 1, config=cfg)

    def backtest_strategy(
        self,
        df: pd.DataFrame,
        initial_capital: float = 10000.0,
        commission_pct: float = 0.001,
        slippage_pct: float = 0.0005,
        use_stop_loss_take_profit: bool = True,
        execute_next_open: bool = True,
        is_crypto: bool = False,
        config: StrategyConfig | None = None,
    ) -> BacktestResult:
        """
        Simulate the exact multi-factor scoring strategy on historical data.

        - Entries trigger on Buy / Strong Buy signals.
        - Exits trigger on Sell / Strong Sell signals, or intrabar ATR Stop Loss / Take Profit.
        - By default, signals formed at bar t-1 close execute on bar t open (no lookahead bias),
          with realistic commission and slippage deductions.
        """
        cfg = config or self.config

        def _error_result(msg: str) -> BacktestResult:
            return BacktestResult(
                initial_capital=initial_capital,
                final_equity=initial_capital,
                total_return=0.0,
                buy_hold_return=0.0,
                closed_trades_count=0,
                open_positions_count=0,
                win_rate=0.0,
                max_drawdown=0.0,
                sharpe_ratio=0.0,
                sortino_ratio=0.0,
                profit_factor=None,
                avg_win_pct=0.0,
                avg_loss_pct=0.0,
                exposure_pct=0.0,
                error=msg,
            )

        if df.empty or len(df) < 55:
            return _error_result("Not enough historical data for backtesting (minimum 55 candles).")

        required_cols = ("RSI", "MACD", "MACD_SIGNAL", "BB_LOWER", "BB_UPPER", "ATR")
        if not all(col in df.columns for col in required_cols):
            df = self.calculate_indicators(df, config=cfg)

        # Find first index where core indicators (RSI & MACD) are both valid.
        valid_mask = df["RSI"].notna() & df["MACD"].notna() & df["MACD_SIGNAL"].notna()
        valid_positions = np.flatnonzero(valid_mask.to_numpy())
        if len(valid_positions) < 5:
            return _error_result("Indicators did not warm up across the available dataset.")

        start_idx = max(int(valid_positions[0]) + 1, 50)
        if start_idx >= len(df) - 1:
            return _error_result("Not enough post-warmup data to simulate trades.")

        # Precompute bar signals using the exact same _evaluate_bar engine as get_latest_signal.
        bar_signals: dict[int, SignalResult] = {}
        first_eval_idx = max(1, start_idx - 1)
        for idx in range(first_eval_idx, len(df)):
            bar_signals[idx] = self._evaluate_bar(df, idx, config=cfg)

        cash = float(initial_capital)
        shares = 0.0
        entry_price = 0.0
        entry_date: pd.Timestamp | None = None
        entry_cost = 0.0
        active_stop_loss: float | None = None
        active_take_profit: float | None = None

        trades: list[Trade] = []
        dates: list[pd.Timestamp] = []
        strategy_equity: list[float] = []
        buy_hold_equity: list[float] = []
        bars_in_market = 0

        bh_start_price = float(df["Open"].iloc[start_idx]) if execute_next_open else float(df["Close"].iloc[start_idx])
        bh_start_price = bh_start_price if bh_start_price > 0 else float(df["Close"].iloc[start_idx])

        for i in range(start_idx, len(df)):
            row = df.iloc[i]
            date = df.index[i]
            bar_open = float(row["Open"])
            bar_high = float(row["High"])
            bar_low = float(row["Low"])
            bar_close = float(row["Close"])

            decision_sig = bar_signals[i - 1] if execute_next_open else bar_signals[i]
            exec_price_base = bar_open if execute_next_open else bar_close

            # 1. Manage existing open position (check Stop Loss / Take Profit / Sell signal)
            if shares > 0:
                exit_triggered = False
                raw_exit_price = exec_price_base
                exit_reason = ""

                if use_stop_loss_take_profit and active_stop_loss is not None and bar_low <= active_stop_loss:
                    # Handle gap-down below stop loss conservatively
                    raw_exit_price = min(bar_open, active_stop_loss)
                    exit_triggered = True
                    exit_reason = "Stop Loss"
                elif use_stop_loss_take_profit and active_take_profit is not None and bar_high >= active_take_profit:
                    raw_exit_price = max(bar_open, active_take_profit)
                    exit_triggered = True
                    exit_reason = "Take Profit"
                elif decision_sig.signal in ("Sell", "Strong Sell"):
                    raw_exit_price = exec_price_base
                    exit_triggered = True
                    exit_reason = f"Signal ({decision_sig.signal})"

                if exit_triggered:
                    fill_price = raw_exit_price * (1.0 - slippage_pct)
                    gross_proceeds = shares * fill_price
                    commission = gross_proceeds * commission_pct
                    net_proceeds = gross_proceeds - commission
                    pnl = net_proceeds - entry_cost
                    ret_pct = (pnl / entry_cost * 100.0) if entry_cost > 0 else 0.0

                    trades.append(
                        Trade(
                            entry_date=entry_date if entry_date is not None else date,
                            entry_price=entry_price,
                            exit_date=date,
                            exit_price=fill_price,
                            shares=shares,
                            pnl=pnl,
                            return_pct=ret_pct,
                            exit_reason=exit_reason,
                            is_open=False,
                        )
                    )
                    cash += net_proceeds
                    shares = 0.0
                    entry_price = 0.0
                    entry_date = None
                    entry_cost = 0.0
                    active_stop_loss = None
                    active_take_profit = None

            # 2. Check for new entry if currently flat
            elif decision_sig.signal in ("Buy", "Strong Buy") and exec_price_base > 0 and cash > 0:
                fill_price = exec_price_base * (1.0 + slippage_pct)
                # Deduct commission from available cash so total spent == cash
                investable = cash / (1.0 + commission_pct)
                shares = investable / fill_price
                entry_cost = cash
                cash = 0.0
                entry_price = fill_price
                entry_date = date

                atr_val = decision_sig.volatility_atr
                if use_stop_loss_take_profit and atr_val is not None and atr_val > 0:
                    active_stop_loss = max(0.0, fill_price - (cfg.sl_atr_mult * atr_val))
                    active_take_profit = fill_price + (cfg.tp_atr_mult * atr_val)
                else:
                    active_stop_loss = None
                    active_take_profit = None

            if shares > 0:
                bars_in_market += 1

            current_equity = cash + (shares * bar_close)
            dates.append(date)
            strategy_equity.append(current_equity)
            buy_hold_equity.append(initial_capital * (bar_close / bh_start_price))

        # Record any still-open trade separately as mark-to-market
        open_positions_count = 0
        if shares > 0:
            open_positions_count = 1
            last_close = float(df["Close"].iloc[-1])
            mark_value = shares * last_close
            unrealized_pnl = mark_value - entry_cost
            unrealized_ret = (unrealized_pnl / entry_cost * 100.0) if entry_cost > 0 else 0.0
            trades.append(
                Trade(
                    entry_date=entry_date if entry_date is not None else df.index[-1],
                    entry_price=entry_price,
                    exit_date=df.index[-1],
                    exit_price=last_close,
                    shares=shares,
                    pnl=unrealized_pnl,
                    return_pct=unrealized_ret,
                    exit_reason="Open Position (Mark-to-Market)",
                    is_open=True,
                )
            )

        equity_df = pd.DataFrame(
            {"Strategy": strategy_equity, "BuyHold": buy_hold_equity},
            index=pd.DatetimeIndex(dates, name="Date"),
        )
        running_max = equity_df["Strategy"].cummax()
        equity_df["Drawdown"] = (equity_df["Strategy"] / running_max - 1.0) * 100.0

        final_equity = float(equity_df["Strategy"].iloc[-1])
        total_return = ((final_equity - initial_capital) / initial_capital) * 100.0
        buy_hold_return = ((float(equity_df["BuyHold"].iloc[-1]) - initial_capital) / initial_capital) * 100.0
        max_drawdown = float(equity_df["Drawdown"].min()) if not equity_df.empty else 0.0

        # Risk-adjusted ratios
        daily_returns = equity_df["Strategy"].pct_change().dropna()
        annual_factor = 365.0 if is_crypto else 252.0
        sharpe_ratio = 0.0
        sortino_ratio = 0.0
        if len(daily_returns) > 1:
            std = float(daily_returns.std(ddof=1))
            mean_ret = float(daily_returns.mean())
            if std > 0:
                sharpe_ratio = (mean_ret / std) * math.sqrt(annual_factor)
            downside = daily_returns[daily_returns < 0]
            if len(downside) > 0:
                downside_dev = math.sqrt(float((downside**2).mean()))
                if downside_dev > 0:
                    sortino_ratio = (mean_ret / downside_dev) * math.sqrt(annual_factor)

        # Closed-trade statistics
        closed_trades = [t for t in trades if not t.is_open]
        closed_count = len(closed_trades)
        wins = [t for t in closed_trades if t.pnl > 0]
        losses = [t for t in closed_trades if t.pnl <= 0]

        win_rate = (len(wins) / closed_count * 100.0) if closed_count > 0 else 0.0
        avg_win_pct = float(np.mean([t.return_pct for t in wins])) if wins else 0.0
        avg_loss_pct = float(np.mean([t.return_pct for t in losses])) if losses else 0.0

        gross_profit = sum(t.pnl for t in wins)
        gross_loss = abs(sum(t.pnl for t in losses))
        if gross_loss > 0:
            profit_factor: float | None = gross_profit / gross_loss
        elif gross_profit > 0:
            profit_factor = float("inf")
        else:
            profit_factor = None

        exposure_pct = (bars_in_market / len(dates) * 100.0) if dates else 0.0

        return BacktestResult(
            initial_capital=initial_capital,
            final_equity=final_equity,
            total_return=total_return,
            buy_hold_return=buy_hold_return,
            closed_trades_count=closed_count,
            open_positions_count=open_positions_count,
            win_rate=win_rate,
            max_drawdown=max_drawdown,
            sharpe_ratio=sharpe_ratio,
            sortino_ratio=sortino_ratio,
            profit_factor=profit_factor,
            avg_win_pct=avg_win_pct,
            avg_loss_pct=avg_loss_pct,
            exposure_pct=exposure_pct,
            equity_curve=equity_df,
            trades=trades,
            error=None,
        )

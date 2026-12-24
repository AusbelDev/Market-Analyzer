from __future__ import annotations

import html
import logging
import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from analyzer import (
    AssetMetadata,
    BacktestResult,
    DataFetchError,
    MarketAnalyzer,
    SignalResult,
    StrategyConfig,
    TickerNotFoundError,
    calculate_position_size,
    format_dual_currency,
    format_dual_parts,
    to_usd_and_mxn,
)
from watchlist import DEFAULT_WATCHLIST, load_watchlist, save_watchlist

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

st.set_page_config(layout="wide", page_title="Intelligent Market Analyzer", page_icon="📈")


# ---------------------------------------------------------------------------
# Cached Data & FX Fetchers (prevents redundant Yahoo Finance calls & rate limits)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def fetch_market_data(symbol: str, period: str, interval: str) -> pd.DataFrame:
    analyzer = MarketAnalyzer()
    return analyzer.get_data(symbol, period=period, interval=interval, raise_on_error=True)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_asset_metadata(symbol: str) -> AssetMetadata:
    analyzer = MarketAnalyzer()
    return analyzer.get_metadata(symbol)


@st.cache_data(ttl=900, show_spinner=False)
def fetch_fx_rate(from_currency: str, to_currency: str) -> float | None:
    analyzer = MarketAnalyzer()
    return analyzer.get_fx_rate(from_currency, to_currency)


def get_native_to_usd(currency: str, usd_to_mxn: float | None) -> float | None:
    code = (currency or "USD").upper()
    if code == "USD":
        return 1.0
    if code == "MXN":
        return (1.0 / usd_to_mxn) if (usd_to_mxn and usd_to_mxn > 0) else None
    return fetch_fx_rate(code, "USD")


def get_signal_colors(signal: str) -> tuple[str, str]:
    if "Strong Buy" in signal:
        return "#006400", "#e6fffa"
    if "Buy" in signal:
        return "#228B22", "#f0fff4"
    if "Strong Sell" in signal:
        return "#8B0000", "#fff5f5"
    if "Sell" in signal:
        return "#D32F2F", "#fff5f5"
    return "#4B4B4B", "#f8f9fa"


def render_dual_metric(
    container,
    label: str,
    value: float | None,
    currency: str,
    usd_to_mxn: float | None,
    native_to_usd: float | None = None,
    *,
    compact: bool = False,
    help_text: str | None = None,
) -> None:
    """Render a metric with primary USD value and secondary MXN value in parentheses."""
    primary, secondary = format_dual_parts(
        value,
        currency=currency,
        usd_to_mxn=usd_to_mxn,
        native_to_usd=native_to_usd,
        compact=compact,
    )
    container.metric(
        label,
        primary,
        f"({secondary})" if secondary is not None else None,
        delta_color="off",
        help=help_text,
    )


def build_technical_chart(
    df: pd.DataFrame,
    symbol: str,
    currency: str,
    usd_to_mxn: float | None,
    native_to_usd: float | None,
    signal_data: SignalResult,
    backtest_res: BacktestResult | None,
    is_crypto: bool,
    interval: str,
    show_trade_markers: bool,
    show_sl_tp: bool,
) -> go.Figure:
    """Build a 4-row interactive Plotly chart: Price+Overlays, Volume, RSI, MACD."""
    fx_note = f" · 1 USD = ${usd_to_mxn:,.2f} MXN" if usd_to_mxn else ""
    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.48, 0.16, 0.18, 0.18],
        subplot_titles=(
            f"{symbol} Price, Moving Averages & Bollinger Bands ({currency}{fx_note})",
            "Volume & 20-Period SMA",
            "RSI (14)",
            "MACD (12, 26, 9)",
        ),
    )

    # Row 1: Candlesticks
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name=f"Price ({currency})",
        ),
        row=1,
        col=1,
    )

    # Moving Averages
    if df["SMA_50"].notna().any():
        fig.add_trace(
            go.Scatter(x=df.index, y=df["SMA_50"], line=dict(color="orange", width=1.2), name="SMA 50"),
            row=1,
            col=1,
        )
    if df["SMA_200"].notna().any():
        fig.add_trace(
            go.Scatter(x=df.index, y=df["SMA_200"], line=dict(color="#1f77b4", width=1.5), name="SMA 200"),
            row=1,
            col=1,
        )
    if df["EMA_20"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["EMA_20"],
                line=dict(color="#00bcd4", width=1.1, dash="dot"),
                name="EMA 20",
            ),
            row=1,
            col=1,
        )

    # Bollinger Bands (normalized columns)
    if df["BB_UPPER"].notna().any() and df["BB_LOWER"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["BB_UPPER"],
                line=dict(color="rgba(150, 150, 150, 0.45)", width=1),
                showlegend=False,
                name="BB Upper",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["BB_LOWER"],
                line=dict(color="rgba(150, 150, 150, 0.45)", width=1),
                fill="tonexty",
                fillcolor="rgba(180, 180, 180, 0.15)",
                name="Bollinger Bands",
            ),
            row=1,
            col=1,
        )

    # Stop Loss & Take Profit horizontal reference lines in USD + MXN
    if show_sl_tp and signal_data.is_valid:
        if signal_data.stop_loss is not None:
            sl_label = format_dual_currency(
                signal_data.stop_loss,
                currency=currency,
                usd_to_mxn=usd_to_mxn,
                native_to_usd=native_to_usd,
            )
            fig.add_hline(
                y=signal_data.stop_loss,
                line_dash="dash",
                line_color="#D32F2F",
                line_width=1.2,
                annotation_text=f"SL ({signal_data.risk_direction}): {sl_label}",
                annotation_position="top left",
                row=1,
                col=1,
            )
        if signal_data.take_profit is not None:
            tp_label = format_dual_currency(
                signal_data.take_profit,
                currency=currency,
                usd_to_mxn=usd_to_mxn,
                native_to_usd=native_to_usd,
            )
            fig.add_hline(
                y=signal_data.take_profit,
                line_dash="dash",
                line_color="#2E7D32",
                line_width=1.2,
                annotation_text=f"TP ({signal_data.risk_direction}): {tp_label}",
                annotation_position="bottom left",
                row=1,
                col=1,
            )

    # Backtest Buy / Sell Trade Markers with dual-currency hover tooltips
    if show_trade_markers and backtest_res is not None and backtest_res.trades:
        buy_dates = [t.entry_date for t in backtest_res.trades]
        buy_prices = [t.entry_price for t in backtest_res.trades]
        buy_texts = [
            f"Buy: {format_dual_currency(t.entry_price, currency=currency, usd_to_mxn=usd_to_mxn, native_to_usd=native_to_usd)}"
            for t in backtest_res.trades
        ]
        fig.add_trace(
            go.Scatter(
                x=buy_dates,
                y=buy_prices,
                mode="markers",
                text=buy_texts,
                hovertemplate="%{text}<br>Date: %{x}<extra></extra>",
                marker=dict(symbol="triangle-up", size=11, color="#00C853", line=dict(color="#004D40", width=1)),
                name="Backtest Buy",
            ),
            row=1,
            col=1,
        )

        closed_trades = [t for t in backtest_res.trades if not t.is_open and t.exit_date is not None]
        if closed_trades:
            sell_dates = [t.exit_date for t in closed_trades]
            sell_prices = [t.exit_price for t in closed_trades]
            sell_texts = [
                f"{t.exit_reason} ({t.return_pct:+.1f}%)<br>"
                f"Exit: {format_dual_currency(t.exit_price, currency=currency, usd_to_mxn=usd_to_mxn, native_to_usd=native_to_usd)}"
                for t in closed_trades
            ]
            fig.add_trace(
                go.Scatter(
                    x=sell_dates,
                    y=sell_prices,
                    mode="markers",
                    text=sell_texts,
                    hovertemplate="%{text}<br>Date: %{x}<extra></extra>",
                    marker=dict(symbol="triangle-down", size=11, color="#FF1744", line=dict(color="#880E4F", width=1)),
                    name="Backtest Exit",
                ),
                row=1,
                col=1,
            )

    # Row 2: Volume + Vol SMA 20
    if "Volume" in df.columns:
        vol_colors = [
            "rgba(38, 166, 154, 0.7)" if close >= open_ else "rgba(239, 83, 80, 0.7)"
            for open_, close in zip(df["Open"], df["Close"], strict=False)
        ]
        fig.add_trace(
            go.Bar(x=df.index, y=df["Volume"], marker_color=vol_colors, name="Volume"),
            row=2,
            col=1,
        )
        if df["Vol_SMA_20"].notna().any():
            fig.add_trace(
                go.Scatter(x=df.index, y=df["Vol_SMA_20"], line=dict(color="#ff9800", width=1.4), name="Vol SMA 20"),
                row=2,
                col=1,
            )

    # Row 3: RSI
    fig.add_trace(
        go.Scatter(x=df.index, y=df["RSI"], line=dict(color="#7b1fa2", width=1.8), name="RSI"),
        row=3,
        col=1,
    )
    fig.add_hline(y=70, line_dash="dash", line_color="red", line_width=1, row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", line_width=1, row=3, col=1)

    # Row 4: MACD with green/red colored histogram
    fig.add_trace(
        go.Scatter(x=df.index, y=df["MACD"], line=dict(color="#1976d2", width=1.4), name="MACD"),
        row=4,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=df["MACD_SIGNAL"], line=dict(color="#f57c00", width=1.4), name="Signal"),
        row=4,
        col=1,
    )
    hist_colors = [
        "rgba(38, 166, 154, 0.8)" if (pd.notna(v) and v >= 0) else "rgba(239, 83, 80, 0.8)"
        for v in df["MACD_HIST"]
    ]
    fig.add_trace(
        go.Bar(x=df.index, y=df["MACD_HIST"], marker_color=hist_colors, name="Histogram"),
        row=4,
        col=1,
    )

    fig.update_layout(
        xaxis_rangeslider_visible=False,
        height=920,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
        margin=dict(l=40, r=20, t=60, b=30),
    )

    # Hide weekend gaps on equity daily charts (preserve 24/7 continuity for crypto)
    if not is_crypto and interval == "1d":
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])

    return fig


def build_equity_chart(
    equity_df: pd.DataFrame,
    currency: str,
    usd_to_mxn: float | None,
    native_to_usd: float | None,
) -> go.Figure:
    """Build a dated Strategy vs. Buy & Hold equity chart (normalized to USD with MXN hover) + Drawdown."""
    # Convert equity series to USD when possible so the y-axis matches the USD account size
    strat_usd = []
    bh_usd = []
    strat_labels = []
    bh_labels = []
    for s_val, b_val in zip(equity_df["Strategy"], equity_df["BuyHold"], strict=False):
        s_u, _ = to_usd_and_mxn(s_val, currency=currency, usd_to_mxn=usd_to_mxn, native_to_usd=native_to_usd)
        b_u, _ = to_usd_and_mxn(b_val, currency=currency, usd_to_mxn=usd_to_mxn, native_to_usd=native_to_usd)
        strat_usd.append(s_u if s_u is not None else s_val)
        bh_usd.append(b_u if b_u is not None else b_val)
        strat_labels.append(
            format_dual_currency(s_val, currency=currency, usd_to_mxn=usd_to_mxn, native_to_usd=native_to_usd)
        )
        bh_labels.append(
            format_dual_currency(b_val, currency=currency, usd_to_mxn=usd_to_mxn, native_to_usd=native_to_usd)
        )

    axis_ccy = "USD" if (usd_to_mxn or currency == "USD") else currency
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.7, 0.3],
        subplot_titles=(f"Equity Curve ({axis_ccy} · hover for USD & MXN)", "Strategy Drawdown (%)"),
    )

    fig.add_trace(
        go.Scatter(
            x=equity_df.index,
            y=strat_usd,
            text=strat_labels,
            hovertemplate="Strategy: %{text}<extra></extra>",
            line=dict(color="#1976d2", width=2.2),
            name="Strategy Equity",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=equity_df.index,
            y=bh_usd,
            text=bh_labels,
            hovertemplate="Buy & Hold: %{text}<extra></extra>",
            line=dict(color="#757575", width=1.8, dash="dot"),
            name="Buy & Hold",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=equity_df.index,
            y=equity_df["Drawdown"],
            fill="tozeroy",
            fillcolor="rgba(211, 47, 47, 0.25)",
            line=dict(color="#D32F2F", width=1.3),
            hovertemplate="Drawdown: %{y:.2f}%<extra></extra>",
            name="Drawdown %",
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        height=460,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=20, t=50, b=20),
    )
    return fig


# ---------------------------------------------------------------------------
# Live FX Rate (USD -> MXN)
# ---------------------------------------------------------------------------
usd_to_mxn = fetch_fx_rate("USD", "MXN")


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "watchlist" not in st.session_state:
    st.session_state["watchlist"] = load_watchlist()

if "selected_ticker" not in st.session_state:
    first_symbol = next(iter(st.session_state["watchlist"].values()), "NVDA")
    st.session_state["selected_ticker"] = first_symbol


# ---------------------------------------------------------------------------
# Sidebar: Custom Search, Watchlist Manager & Configurable Parameters
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("🔍 Ticker & Settings")
    if usd_to_mxn is not None:
        st.caption(f"💱 Live FX: **$1.00 USD = ${usd_to_mxn:,.2f} MXN**")
    else:
        st.caption("💱 Live USD/MXN FX rate unavailable; showing native currency.")

    with st.form("custom_ticker_form", clear_on_submit=False):
        custom_symbol = st.text_input("Analyze Any Ticker", placeholder="e.g., AAPL, MSFT, ETH-USD, SPY")
        col_go, col_add = st.columns(2)
        submitted_analyze = col_go.form_submit_button("Analyze", width="stretch")
        submitted_add = col_add.form_submit_button("Add to List", width="stretch")

    if submitted_analyze and custom_symbol.strip():
        st.session_state["selected_ticker"] = custom_symbol.strip().upper()
    elif submitted_add and custom_symbol.strip():
        sym = custom_symbol.strip().upper()
        meta = fetch_asset_metadata(sym)
        display_name = meta.name if meta.name != sym else sym
        st.session_state["watchlist"][display_name] = sym
        save_watchlist(st.session_state["watchlist"])
        st.session_state["selected_ticker"] = sym
        st.success(f"Added {display_name} ({sym})")

    st.divider()

    # Data Timeframe Controls (defaults to best-practice 2y / 1d)
    st.subheader("⏱️ Data Timeframe")
    period = st.selectbox("History Period", options=["6mo", "1y", "2y", "5y", "max"], index=2)
    interval = st.selectbox("Candle Interval", options=["1d", "1wk", "1h"], index=0)
    if interval == "1h" and period in ("5y", "max"):
        st.caption("Yahoo Finance limits `1h` data to the past 730 days (`2y`).")

    # Risk & Strategy Parameters
    with st.expander("⚙️ Risk & Backtest Parameters"):
        account_size_usd = st.number_input("Account Size (USD)", min_value=100.0, value=10000.0, step=1000.0)
        if usd_to_mxn is not None:
            st.caption(f"Equivalent: **${account_size_usd * usd_to_mxn:,.2f} MXN**")
        risk_pct = st.slider("Risk per Trade (%)", min_value=0.25, max_value=5.0, value=1.0, step=0.25)
        sl_atr_mult = st.slider("Stop Loss (× ATR)", min_value=0.5, max_value=5.0, value=2.0, step=0.25)
        tp_atr_mult = st.slider("Take Profit (× ATR)", min_value=1.0, max_value=6.0, value=3.0, step=0.25)
        commission_pct = st.number_input("Commission (%)", min_value=0.0, max_value=2.0, value=0.10, step=0.05) / 100.0
        slippage_pct = st.number_input("Slippage (%)", min_value=0.0, max_value=1.0, value=0.05, step=0.05) / 100.0
        use_sl_tp_bt = st.checkbox("Enforce ATR SL/TP in Backtest", value=True)
        execute_next_open = st.checkbox(
            "Execute on Next Bar Open",
            value=True,
            help="Avoids lookahead bias by filling signals generated at bar close on the next bar's open.",
        )

    # Watchlist Management
    with st.expander("📋 Manage Watchlist"):
        current_watchlist: dict[str, str] = st.session_state["watchlist"]
        if current_watchlist:
            to_remove = st.selectbox("Remove Ticker", options=list(current_watchlist.keys()))
            c_rm, c_rst = st.columns(2)
            if c_rm.button("Remove", width="stretch"):
                if len(current_watchlist) > 1:
                    removed_sym = current_watchlist.pop(to_remove)
                    save_watchlist(current_watchlist)
                    if st.session_state["selected_ticker"] == removed_sym:
                        st.session_state["selected_ticker"] = next(iter(current_watchlist.values()))
                    st.rerun()
                else:
                    st.warning("Keep at least one item in the watchlist.")
            if c_rst.button("Reset Defaults", width="stretch"):
                st.session_state["watchlist"] = dict(DEFAULT_WATCHLIST)
                save_watchlist(st.session_state["watchlist"])
                st.rerun()

    st.divider()
    if st.button("🔄 Refresh Market Data", width="stretch"):
        st.cache_data.clear()
        st.rerun()


strategy_config = StrategyConfig(sl_atr_mult=sl_atr_mult, tp_atr_mult=tp_atr_mult)
analyzer = MarketAnalyzer(config=strategy_config)


# ---------------------------------------------------------------------------
# Main Page Header
# ---------------------------------------------------------------------------
st.title("📈 Intelligent Market Analyzer")
fx_banner = f" · 💱 **$1.00 USD = ${usd_to_mxn:,.2f} MXN**" if usd_to_mxn else ""
st.markdown(
    f"Technical analysis, regime-aware multi-factor scoring, and unified backtesting · "
    f"Active view: **{period}** history / **{interval}** candles{fx_banner}."
)


# ---------------------------------------------------------------------------
# Watchlist Summary Grid (Cached, Shared Period/Interval — Zero Duplicate Calls)
# ---------------------------------------------------------------------------
st.header("📋 Watchlist Summary")
watchlist: dict[str, str] = st.session_state["watchlist"]
watchlist_items = list(watchlist.items())
cols_per_row = min(max(len(watchlist_items), 1), 4)

for row_start in range(0, len(watchlist_items), cols_per_row):
    row_slice = watchlist_items[row_start : row_start + cols_per_row]
    cols = st.columns(cols_per_row)
    for col, (name, symbol) in zip(cols, row_slice, strict=False):
        with col:
            try:
                df_summary = fetch_market_data(symbol, period=period, interval=interval)
                meta = fetch_asset_metadata(symbol)
                native_to_usd = get_native_to_usd(meta.currency, usd_to_mxn)
                df_summary = analyzer.calculate_indicators(df_summary, config=strategy_config)
                sig = analyzer.get_latest_signal(df_summary, config=strategy_config)

                color, bg_color = get_signal_colors(sig.signal)
                usd_price_str, mxn_price_str = format_dual_parts(
                    sig.current_price,
                    currency=meta.currency,
                    usd_to_mxn=usd_to_mxn,
                    native_to_usd=native_to_usd,
                )
                mxn_inline = (
                    f"<span style='font-size:0.82em; color:#444; font-weight:normal;'>({mxn_price_str})</span>"
                    if mxn_price_str
                    else ""
                )
                pct_str = f"{sig.pct_change:+.2f}%" if sig.pct_change is not None else "N/A"
                pct_color = "#1b5e20" if (sig.pct_change or 0) >= 0 else "#b71c1c"
                rsi_str = f"{sig.rsi:.1f}" if sig.rsi is not None else "N/A"
                as_of_str = sig.as_of.strftime("%Y-%m-%d") if sig.as_of is not None else "N/A"
                is_selected = st.session_state["selected_ticker"] == symbol
                border_style = f"2px solid {color}" if is_selected else f"1px solid {color}33"

                safe_name = html.escape(name)
                safe_symbol = html.escape(symbol)

                st.markdown(
                    f"""
                    <div style="background-color:{bg_color}; padding:14px; border-radius:10px;
                                border-left: 5px solid {color}; border: {border_style}; margin-bottom:8px;">
                        <div style="display:flex; justify-content:space-between; align-items:baseline;">
                            <h4 style="margin:0; color:#31333F;">{safe_name}</h4>
                            <span style="font-size:0.8em; color:#5f6368;">{safe_symbol} · {meta.currency}</span>
                        </div>
                        <p style="margin:6px 0 2px 0; font-size:1.12em; color:#111; line-height:1.35;">
                            <b>{usd_price_str}</b> {mxn_inline}
                            <span style="font-size:0.82em; color:{pct_color}; margin-left:6px;">{pct_str}</span>
                        </p>
                        <p style="margin:2px 0; font-size:1.15em; color:{color};"><b>{sig.signal}</b>
                            <span style="font-size:0.78em; color:#555;">(Score: {sig.score:+.2f})</span>
                        </p>
                        <p style="margin:4px 0 0 0; font-size:0.78em; color:#5f6368;">
                            RSI: {rsi_str} · Trend: {sig.trend} · {as_of_str}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                btn_label = f"Viewing {name}" if is_selected else f"Analyze {name}"
                if st.button(btn_label, key=f"btn_{symbol}", width="stretch", disabled=is_selected):
                    st.session_state["selected_ticker"] = symbol
                    st.rerun()
            except TickerNotFoundError:
                st.error(f"**{name}** ({symbol}): Symbol not found or no data for `{period}/{interval}`.")
            except DataFetchError as exc:
                st.warning(f"**{name}** ({symbol}): Temporary fetch error ({exc}).")
            except Exception as exc:
                st.error(f"**{name}** ({symbol}): Unexpected error ({exc}).")

st.divider()


# ---------------------------------------------------------------------------
# Detailed Analysis Section (Persisted via st.session_state)
# ---------------------------------------------------------------------------
ticker_to_analyze: str | None = st.session_state.get("selected_ticker")

if not ticker_to_analyze:
    st.info("Select a ticker from the watchlist or enter one in the sidebar to inspect detailed charts.")
else:
    with st.spinner(f"Loading analysis for {ticker_to_analyze}..."):
        try:
            df = fetch_market_data(ticker_to_analyze, period=period, interval=interval)
            metadata = fetch_asset_metadata(ticker_to_analyze)
        except TickerNotFoundError as exc:
            st.error(str(exc))
            df = pd.DataFrame()
            metadata = AssetMetadata(symbol=ticker_to_analyze, name=ticker_to_analyze)
        except DataFetchError as exc:
            st.error(f"Could not reach market data provider: {exc}")
            df = pd.DataFrame()
            metadata = AssetMetadata(symbol=ticker_to_analyze, name=ticker_to_analyze)

    if not df.empty:
        native_to_usd = get_native_to_usd(metadata.currency, usd_to_mxn)
        df = analyzer.calculate_indicators(df, config=strategy_config)
        signal_data = analyzer.get_latest_signal(df, config=strategy_config)

        # Asset Header & Metadata Strip
        header_col, meta_col = st.columns([2, 3])
        with header_col:
            st.subheader(f"{metadata.name} ({metadata.symbol})")
            as_of_label = signal_data.as_of.strftime("%Y-%m-%d %H:%M") if signal_data.as_of is not None else "N/A"
            tags = [t for t in (metadata.asset_type, metadata.sector, metadata.exchange, f"Native: {metadata.currency}") if t]
            st.caption(f"{' · '.join(tags)} · Last bar: {as_of_label}")

        with meta_col:
            m1, m2, m3 = st.columns(3)
            render_dual_metric(m1, "52W Low", metadata.fifty_two_week_low, metadata.currency, usd_to_mxn, native_to_usd)
            render_dual_metric(m2, "52W High", metadata.fifty_two_week_high, metadata.currency, usd_to_mxn, native_to_usd)
            render_dual_metric(
                m3,
                "Market Cap",
                metadata.market_cap,
                metadata.currency,
                usd_to_mxn,
                native_to_usd,
                compact=True,
            )

        # Signal Banner
        if not signal_data.is_valid:
            st.warning(f"⚠️ **{signal_data.signal.upper()}** — {signal_data.error}")
        elif "Strong Buy" in signal_data.signal:
            st.success(f"🔥 **{signal_data.signal.upper()}** — Strong bullish confluence across trend and momentum indicators.")
        elif "Buy" in signal_data.signal:
            st.success(f"✅ **{signal_data.signal.upper()}** — Favorable bullish setup detected.")
        elif "Strong Sell" in signal_data.signal:
            st.error(f"🛑 **{signal_data.signal.upper()}** — Significant downward pressure detected. Extreme caution advised.")
        elif "Sell" in signal_data.signal:
            st.error(f"⚠️ **{signal_data.signal.upper()}** — Bearish signals detected. Consider tightening stops or reducing exposure.")
        else:
            st.info(f"⚖️ **{signal_data.signal.upper()}** — Mixed or neutral signals; waiting for clearer confirmation.")

        # Key Metrics Row
        k1, k2, k3, k4, k5 = st.columns([1.4, 1.0, 1.0, 1.0, 1.2])
        cur_usd_str, cur_mxn_str = format_dual_parts(
            signal_data.current_price,
            currency=metadata.currency,
            usd_to_mxn=usd_to_mxn,
            native_to_usd=native_to_usd,
        )
        chg_usd, _ = to_usd_and_mxn(
            signal_data.price_change,
            currency=metadata.currency,
            usd_to_mxn=usd_to_mxn,
            native_to_usd=native_to_usd,
        )
        delta_str = None
        if chg_usd is not None and signal_data.pct_change is not None:
            delta_str = f"{chg_usd:+.2f} USD ({signal_data.pct_change:+.2f}%)"
        elif signal_data.price_change is not None and signal_data.pct_change is not None:
            delta_str = f"{signal_data.price_change:+.2f} ({signal_data.pct_change:+.2f}%)"

        k1.metric(
            "Current Price",
            cur_usd_str,
            delta_str,
            help=format_dual_currency(
                signal_data.current_price,
                currency=metadata.currency,
                usd_to_mxn=usd_to_mxn,
                native_to_usd=native_to_usd,
            ),
        )
        if cur_mxn_str:
            k1.caption(f"({cur_mxn_str})")

        k2.metric(
            "Signal Score",
            f"{signal_data.score:+.2f}",
            help=(
                f"Regime-weighted multi-factor score (range approx. -{signal_data.max_possible_score:.1f} to "
                f"+{signal_data.max_possible_score:.1f}).\n\n"
                f">= +{strategy_config.strong_buy_threshold:.1f}: Strong Buy | "
                f">= +{strategy_config.buy_threshold:.1f}: Buy\n"
                f"<= {strategy_config.sell_threshold:.1f}: Sell | "
                f"<= {strategy_config.strong_sell_threshold:.1f}: Strong Sell"
            ),
        )
        k3.metric(
            "RSI (14)",
            f"{signal_data.rsi:.2f}" if signal_data.rsi is not None else "N/A",
            help="< 30: Oversold (Bullish mean-reversion) | > 70: Overbought (Bearish mean-reversion)",
        )
        k4.metric(
            "Trend (SMA 200)",
            signal_data.trend,
            help="Price compared against the 200-period Simple Moving Average (N/A if insufficient bars).",
        )
        adx_label = f"{signal_data.regime} ({signal_data.adx:.1f})" if signal_data.adx is not None else signal_data.regime
        k5.metric(
            "Market Regime (ADX)",
            adx_label,
            help="ADX >= 25 favors trend indicators (MACD/MAs); ADX < 25 favors mean-reversion (RSI/Bollinger Bands).",
        )

        # Convert user's USD account size into the asset's native currency for dimensionally accurate sizing & backtest
        account_size_native = (
            account_size_usd / native_to_usd if (native_to_usd is not None and native_to_usd > 0) else account_size_usd
        )

        # Risk Management & Position Sizing
        st.markdown(f"### 🛡️ Risk Management & Position Sizing ({signal_data.risk_direction} Bias)")
        pos_sizing = calculate_position_size(
            price=signal_data.current_price,
            stop_loss=signal_data.stop_loss,
            account_size=account_size_native,
            risk_pct=risk_pct,
        )

        r1, r2, r3, r4 = st.columns(4)
        sl_formula = (
            f"Price - {sl_atr_mult}×ATR" if signal_data.risk_direction == "Long" else f"Price + {sl_atr_mult}×ATR"
        )
        tp_formula = (
            f"Price + {tp_atr_mult}×ATR" if signal_data.risk_direction == "Long" else f"Price - {tp_atr_mult}×ATR"
        )
        render_dual_metric(
            r1,
            f"Stop Loss ({signal_data.risk_direction})",
            signal_data.stop_loss,
            metadata.currency,
            usd_to_mxn,
            native_to_usd,
            help_text=f"Direction-aware stop level ({sl_formula}).",
        )
        render_dual_metric(
            r2,
            f"Take Profit ({signal_data.risk_direction})",
            signal_data.take_profit,
            metadata.currency,
            usd_to_mxn,
            native_to_usd,
            help_text=f"Direction-aware profit target ({tp_formula}).",
        )
        render_dual_metric(
            r3,
            "Volatility (ATR 14)",
            signal_data.volatility_atr,
            metadata.currency,
            usd_to_mxn,
            native_to_usd,
            help_text="Average True Range over 14 bars.",
        )
        if pos_sizing is not None:
            pos_val_dual = format_dual_currency(
                pos_sizing.position_value,
                currency=metadata.currency,
                usd_to_mxn=usd_to_mxn,
                native_to_usd=native_to_usd,
            )
            acct_dual = format_dual_currency(account_size_usd, currency="USD", usd_to_mxn=usd_to_mxn)
            risk_amt_dual = format_dual_currency(
                pos_sizing.risk_amount,
                currency=metadata.currency,
                usd_to_mxn=usd_to_mxn,
                native_to_usd=native_to_usd,
            )
            risk_unit_dual = format_dual_currency(
                pos_sizing.risk_per_share,
                currency=metadata.currency,
                usd_to_mxn=usd_to_mxn,
                native_to_usd=native_to_usd,
            )
            pos_usd_str, pos_mxn_str = format_dual_parts(
                pos_sizing.position_value,
                currency=metadata.currency,
                usd_to_mxn=usd_to_mxn,
                native_to_usd=native_to_usd,
            )
            r4.metric(
                f"Suggested Size ({risk_pct:.2g}% Risk)",
                f"{pos_sizing.suggested_shares:,.2f} units",
                pos_usd_str,
                delta_color="off",
                help=(
                    f"Position value: {pos_val_dual}\n\n"
                    f"Based on {acct_dual} account risking {risk_amt_dual} "
                    f"({risk_unit_dual}/unit stop distance)."
                    + (" Capped at 100% of account size." if pos_sizing.capped_by_account else "")
                ),
            )
            if pos_mxn_str:
                r4.caption(f"({pos_mxn_str})")
        else:
            r4.metric("Suggested Size", "N/A")

        # Run Backtest ONCE using the already-fetched & calculated `df` (no duplicate network call!)
        backtest_res = analyzer.backtest_strategy(
            df,
            initial_capital=account_size_native,
            commission_pct=commission_pct,
            slippage_pct=slippage_pct,
            use_stop_loss_take_profit=use_sl_tp_bt,
            execute_next_open=execute_next_open,
            is_crypto=metadata.is_crypto,
            config=strategy_config,
        )

        # Chart Display Toggles
        opt1, opt2, _ = st.columns([1.2, 1.2, 3])
        show_sl_tp = opt1.checkbox("Show Stop Loss / Take Profit lines", value=True)
        show_trade_markers = opt2.checkbox("Overlay Backtest Buy/Sell markers", value=True)

        # Interactive 4-Row Technical Chart
        tech_fig = build_technical_chart(
            df=df,
            symbol=metadata.symbol,
            currency=metadata.currency,
            usd_to_mxn=usd_to_mxn,
            native_to_usd=native_to_usd,
            signal_data=signal_data,
            backtest_res=backtest_res if backtest_res.error is None else None,
            is_crypto=metadata.is_crypto,
            interval=interval,
            show_trade_markers=show_trade_markers,
            show_sl_tp=show_sl_tp,
        )
        st.plotly_chart(tech_fig, width="stretch")

        # Unified Strategy Backtest Panel
        with st.expander(f"🧪 Strategy Backtest ({period} / {interval} — Unified Scoring Model)", expanded=True):
            if backtest_res.error:
                st.warning(backtest_res.error)
            else:
                alpha = backtest_res.total_return - backtest_res.buy_hold_return
                b1, b2, b3, b4 = st.columns(4)
                b1.metric("Strategy Return", f"{backtest_res.total_return:+.2f}%", f"{alpha:+.2f}% vs Buy & Hold")
                b2.metric("Buy & Hold Return", f"{backtest_res.buy_hold_return:+.2f}%")
                b3.metric(
                    "Win Rate (Closed)",
                    f"{backtest_res.win_rate:.1f}%",
                    f"{backtest_res.closed_trades_count} closed / {backtest_res.open_positions_count} open",
                    delta_color="off",
                )
                init_dual = format_dual_currency(
                    backtest_res.initial_capital,
                    currency=metadata.currency,
                    usd_to_mxn=usd_to_mxn,
                    native_to_usd=native_to_usd,
                )
                render_dual_metric(
                    b4,
                    "Final Equity",
                    backtest_res.final_equity,
                    metadata.currency,
                    usd_to_mxn,
                    native_to_usd,
                    help_text=f"Starting capital: {init_dual}",
                )

                r_col1, r_col2, r_col3, r_col4, r_col5 = st.columns(5)
                r_col1.metric("Max Drawdown", f"{backtest_res.max_drawdown:.2f}%")
                r_col2.metric("Sharpe Ratio", f"{backtest_res.sharpe_ratio:.2f}")
                r_col3.metric("Sortino Ratio", f"{backtest_res.sortino_ratio:.2f}")
                if backtest_res.profit_factor is None:
                    pf_str = "N/A"
                elif math.isinf(backtest_res.profit_factor):
                    pf_str = "∞"
                else:
                    pf_str = f"{backtest_res.profit_factor:.2f}"
                r_col4.metric("Profit Factor", pf_str)
                r_col5.metric(
                    "Time in Market",
                    f"{backtest_res.exposure_pct:.1f}%",
                    f"Avg W {backtest_res.avg_win_pct:+.1f}% / L {backtest_res.avg_loss_pct:+.1f}%",
                    delta_color="off",
                )

                # Dated Equity & Drawdown Chart
                st.plotly_chart(
                    build_equity_chart(
                        backtest_res.equity_curve,
                        currency=metadata.currency,
                        usd_to_mxn=usd_to_mxn,
                        native_to_usd=native_to_usd,
                    ),
                    width="stretch",
                )

                # Trade Log Table with USD ($... MXN) prices & PnL
                if backtest_res.trades:
                    st.markdown("#### 📒 Simulated Trade Log")
                    trade_rows = [
                        {
                            "Status": "Open" if t.is_open else "Closed",
                            "Entry Date": t.entry_date.strftime("%Y-%m-%d"),
                            "Entry Price": format_dual_currency(
                                t.entry_price,
                                currency=metadata.currency,
                                usd_to_mxn=usd_to_mxn,
                                native_to_usd=native_to_usd,
                            ),
                            "Exit Date": t.exit_date.strftime("%Y-%m-%d") if t.exit_date is not None else "—",
                            "Exit Price": (
                                format_dual_currency(
                                    t.exit_price,
                                    currency=metadata.currency,
                                    usd_to_mxn=usd_to_mxn,
                                    native_to_usd=native_to_usd,
                                )
                                if t.exit_price is not None
                                else "—"
                            ),
                            "Units": round(t.shares, 4),
                            "PnL": format_dual_currency(
                                t.pnl,
                                currency=metadata.currency,
                                usd_to_mxn=usd_to_mxn,
                                native_to_usd=native_to_usd,
                                signed=True,
                            ),
                            "Return (%)": round(t.return_pct, 2),
                            "Exit Reason": t.exit_reason,
                        }
                        for t in backtest_res.trades
                    ]
                    st.dataframe(pd.DataFrame(trade_rows), width="stretch", hide_index=True)
                else:
                    st.info("No trades were triggered under the current strategy thresholds in this period.")

                st.caption(
                    f"Assumptions: Starting capital {init_dual} · "
                    f"Commission {commission_pct * 100:.2f}%/side · "
                    f"Slippage {slippage_pct * 100:.2f}%/side · "
                    f"ATR SL/TP {'Enabled' if use_sl_tp_bt else 'Disabled'} · "
                    f"Execution: {'Next Bar Open' if execute_next_open else 'Same Bar Close'}."
                )

        # Signal Breakdown Expander
        with st.expander("🔍 Detailed Signal Breakdown & Scoring Logic"):
            st.write(f"**Signal:** `{signal_data.signal}` · **Score:** `{signal_data.score:+.2f}` · **Regime:** `{signal_data.regime}`")
            st.write("**Contributing Factors:**")
            if signal_data.reasons:
                for reason in signal_data.reasons:
                    st.write(f"- {reason}")
            else:
                st.write("- No active trigger conditions on the latest bar.")
            st.info(
                "Scoring combines RSI (mean-reversion), Bollinger Bands (mean-reversion), MACD crossovers, "
                "SMA 200 trend, SMA 50/200 Golden & Death Crosses, EMA 20/SMA 50 alignment, and direction-aware "
                "volume confirmation, weighted dynamically by the ADX market regime."
            )

        # Raw Indicator Data Expander
        with st.expander("📄 View Raw Indicator Data"):
            st.dataframe(df.sort_index(ascending=False), width="stretch")

st.markdown("---")
st.caption("Disclaimer: This tool is for informational and educational purposes only and does not constitute financial advice.")

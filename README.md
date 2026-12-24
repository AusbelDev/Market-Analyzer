# 📈 Intelligent Market Analyzer

An interactive dashboard for analyzing Stocks, ETFs, and Crypto using regime-aware technical indicators, risk-managed position sizing, and unified strategy backtesting. Built with **Streamlit**, **Plotly**, **Pandas**, and **pandas-ta**.

## 🚀 Features

- **Real-Time Cached Analysis & Dual Currency (USD + MXN)**: Fetches live market data, asset metadata, and live `USD/MXN` exchange rates via `yfinance` with Streamlit caching (`@st.cache_data`), displaying all prices, risk levels, equity, and trade logs in both **USD** and **MXN** (e.g., `$199.00 USD ($3,980.00 MXN)`).
- **Custom Ticker Search & Editable Watchlist**: Analyze any ticker on demand and add/remove watchlist items (persisted locally to `watchlist.json`).
- **Normalized Technical Indicators**: Automatically calculates RSI (14), MACD (12, 26, 9), SMA (50/200), EMA (20), Bollinger Bands (20, 2.0), ATR (14), ADX (14), and Volume SMA (20).
- **Regime-Aware Multi-Factor Scoring**: Dynamically weights trend vs. mean-reversion indicators based on ADX, incorporates Golden/Death Crosses and EMA/SMA alignment, and applies direction-aware volume confirmation.
- **Direction-Aware Risk Management & Position Sizing**: Computes dynamic ATR-based **Stop Loss** and **Take Profit** levels tailored to Long vs. Short signal bias, plus risk-based unit sizing for your account size and risk %.
- **Unified Strategy Backtesting**: Simulates the *exact same* scoring engine used for live signals with next-bar open execution, configurable commissions & slippage, intrabar ATR Stop Loss / Take Profit checks, Max Drawdown, Sharpe & Sortino ratios, Profit Factor, Trade Log, and a dated Strategy vs. Buy & Hold equity & drawdown chart.
- **4-Row Interactive Charts**: Candlestick chart with MAs, Bollinger Bands, Stop Loss/Take Profit reference lines, and Backtest Buy/Sell markers, paired with Volume + Vol SMA 20, RSI, and color-coded MACD subplots.

## 🛠️ Installation

This project uses [uv](https://github.com/astral-sh/uv) for fast Python package management.

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd Market-Analyzer
   ```

2. **Install dependencies:**
   ```bash
   uv sync
   ```

## 🏃 Usage

Run the Streamlit application using the provided helper script:

```bash
./run.sh
```

Or directly via `uv`:

```bash
uv run streamlit run app.py
```

Open your browser at `http://localhost:8501` to view the dashboard.

## 📊 Strategy Logic

The analyzer evaluates each bar using an ADX regime-weighted scoring model:

- **Regime Weighting (ADX 14):**
  - **Trending (`ADX >= 25`)**: Trend/momentum signals weighted `1.25×`, mean-reversion signals weighted `0.75×`.
  - **Ranging (`ADX < 25`)**: Mean-reversion signals weighted `1.25×`, trend/momentum signals weighted `0.75×`.
- **Bullish (+) / Bearish (-) Factors:**
  - RSI Oversold (`< 30`, `+2`) / Overbought (`> 70`, `-2`)
  - MACD Bullish (`+2`) / Bearish (`-2`) Crossover
  - Lower (`+1`) / Upper (`-1`) Bollinger Band touch
  - Long-term trend: Price above (`+1`) / below (`-1`) SMA 200 (neutral if SMA 200 unavailable)
  - Moving average alignment: Golden/Death Cross (`±1`) and Price/EMA 20/SMA 50 alignment (`±0.5`)
  - Direction-aware high volume (`> 1.2× Vol SMA 20`): `+0.5` on bullish bars, `-0.5` on bearish bars

**Signal Thresholds:**
- **`>= +3.0`**: Strong Buy
- **`>= +1.5`**: Buy
- **`-1.5 < score < +1.5`**: Hold
- **`<= -1.5`**: Sell
- **`<= -3.0`**: Strong Sell

## 🧪 Testing & Linting

```bash
uv run pytest
uv run ruff check .
```

## 📂 Project Structure

- `app.py`: Streamlit UI, caching, interactive Plotly charts, sidebar controls, and backtest reporting.
- `analyzer.py`: Core data models, data/metadata fetching, normalized indicator calculation, regime-aware signal scoring, position sizing, and backtest engine.
- `watchlist.py`: Local JSON watchlist persistence with safe fallback defaults.
- `tests/test_analyzer.py`: Offline unit test suite covering indicators, edge cases, signals, risk sizing, backtesting, and watchlist persistence.
- `pyproject.toml`: Project configuration and dependencies.
- `run.sh`: Quick start script.

---
*Disclaimer: This tool is for informational and educational purposes only and does not constitute financial advice. Always do your own research.*

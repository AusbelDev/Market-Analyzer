# 📈 Intelligent Market Analyzer

A powerful, interactive dashboard for analyzing Stocks, ETFs, and Crypto using advanced technical indicators. Built with **Streamlit**, **Plotly**, and **Pandas**.

## 🚀 Features

- **Real-Time Analysis**: Fetches live market data using `yfinance`.
- **Technical Indicators**: Automatically calculates RSI, MACD, SMA (50/200), EMA, Bollinger Bands, and ATR.
- **Smart Signal System**: Generates **Buy**, **Strong Buy**, **Sell**, or **Strong Sell** signals based on a multi-factor scoring algorithm.
- **Interactive Charts**: Zoomable, detailed candlestick charts with overlaid indicators.
- **Strategy Backtesting**: Simulates a trading strategy over the last 2 years to verify performance metrics (Win Rate, ROI).
- **Risk Management**: Provides dynamic **Stop Loss** and **Take Profit** levels based on market volatility (ATR).
- **Watchlist Dashboard**: Quick summary of key assets (e.g., Bitcoin, NVIDIA, S&P 500/IVV).

## 🛠️ Installation

This project uses [uv](https://github.com/astral-sh/uv) for fast Python package management.

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd stocks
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

The analyzer uses a weighted scoring system to generate signals:

- **+ Points (Bullish):** RSI < 30 (Oversold), MACD Bullish Crossover, Price touching Lower Bollinger Band, Price > SMA 200 (Uptrend).
- **- Points (Bearish):** RSI > 70 (Overbought), MACD Bearish Crossover, Price touching Upper Bollinger Band, Price < SMA 200 (Downtrend).

**Scores:**
- **> 3:** Strong Buy
- **> 1.5:** Buy
- **< -1.5:** Sell
- **< -3:** Strong Sell

## 📂 Project Structure

- `app.py`: Main Streamlit application file containing the UI layout.
- `analyzer.py`: Core logic for data fetching (`yfinance`), indicator calculation (`pandas-ta`), and signal generation.
- `pyproject.toml`: Project configuration and dependencies.
- `run.sh`: Quick start script.

---
*Disclaimer: This tool is for informational purposes only and does not constitute financial advice. Always do your own research.*

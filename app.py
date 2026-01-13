import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
from analyzer import MarketAnalyzer

# Page Config
st.set_page_config(layout="wide", page_title="Market Analyzer", page_icon="📈")

# Initialize Analyzer
analyzer = MarketAnalyzer()

# Title
st.title("📈 Intelligent Market Analyzer")
st.markdown("Analyze Stocks, ETFs, and Crypto with technical indicators.")

# Sidebar Controls
# (Removed to simplify UI for best-practice defaults)

# Fixed Watchlist
watchlist = {
    "Bitcoin": "BTC-USD",
    "IVV Peso (ETF)": "IVVPESO.MX",
    "NVIDIA": "NVDA"
}

# Best Practice Defaults
# Period: 2 Years (Required for reliable Backtesting & SMA 200)
# Interval: Daily (Best for Swing Trading signals)
period = "2y"
interval = "1d"

st.caption(f"Analysis fixed to **{period}** history with **{interval}** candles for optimal signal accuracy.")

# Dashboard Summary
st.header("📋 Watchlist Summary")
summary_cols = st.columns(len(watchlist))

selected_ticker = None

for i, (name, symbol) in enumerate(watchlist.items()):
    with summary_cols[i]:
        df_summary = analyzer.get_data(symbol, period="1y", interval="1d")
        if not df_summary.empty:
            df_summary = analyzer.calculate_indicators(df_summary)
            sig_data = analyzer.get_latest_signal(df_summary)
            
            # Color coding for the signal
            signal = sig_data['signal']
            if "Strong Buy" in signal:
                color = "#006400" # Dark Green
                bg_color = "#e6fffa"
            elif "Buy" in signal:
                color = "#228B22" # Forest Green
                bg_color = "#f0fff4"
            elif "Strong Sell" in signal:
                color = "#8B0000" # Dark Red
                bg_color = "#fff5f5"
            elif "Sell" in signal:
                color = "#FF0000" # Red
                bg_color = "#fff5f5"
            else:
                color = "#4B4B4B" # Gray
                bg_color = "#f8f9fa"
            
            st.markdown(f"""
                <div style="background-color:{bg_color}; padding:15px; border-radius:10px; border-left: 5px solid {color}; border: 1px solid {color}33;">
                    <h3 style="margin:0; color:#31333F;">{name}</h3>
                    <p style="margin:5px 0; color:#5f6368;">{symbol}</p>
                    <p style="margin:0; font-size:1.2em;">Price: <b>${sig_data['current_price']:,.2f}</b></p>
                    <p style="margin:5px 0; font-size:1.3em; color:{color};"><b>{signal}</b></p>
                </div>
            """, unsafe_allow_html=True)
            
            if st.button(f"Analyze {name}", key=f"btn_{symbol}"):
                selected_ticker = symbol
        else:
            st.error(f"Error loading {name}")

st.divider()

# Detailed Analysis Section
if selected_ticker:
    ticker_to_analyze = selected_ticker
else:
    # Default to first one or stay empty
    st.info("Click an 'Analyze' button above to see detailed charts.")
    ticker_to_analyze = None

if ticker_to_analyze:
    with st.spinner(f"Generating detailed report for {ticker_to_analyze}..."):
        df = analyzer.get_data(ticker_to_analyze, period, interval)
        
        if df.empty:
            st.error(f"No data found for {ticker_to_analyze}. Please check the symbol and try again.")
        else:
            # Calculate Indicators
            df = analyzer.calculate_indicators(df)
            
            # Get Latest Signal
            signal_data = analyzer.get_latest_signal(df)

            # Display Detailed Signal Banner
            signal = signal_data['signal']
            if "Strong Buy" in signal:
                st.success(f"🔥 **{signal.upper()}** - Market conditions are highly favorable according to current indicators.")
            elif "Buy" in signal:
                st.success(f"✅ **{signal.upper()}** - Positive trend and momentum detected.")
            elif "Strong Sell" in signal:
                st.error(f"🛑 **{signal.upper()}** - Significant downward pressure detected. Extreme caution advised.")
            elif "Sell" in signal:
                st.error(f"⚠️ **{signal.upper()}** - Negative signals detected. Consider reducing position.")
            else:
                st.info(f"⚖️ **{signal.upper()}** - No clear direction. Suggest waiting for a stronger signal.")

            # Display Key Metrics
            col1, col2, col3, col4 = st.columns(4)
            
            current_price = df['Close'].iloc[-1]
            price_change = df['Close'].iloc[-1] - df['Close'].iloc[-2]
            pct_change = (price_change / df['Close'].iloc[-2]) * 100
            
            col1.metric("Current Price", f"${current_price:.2f}", f"{price_change:.2f} ({pct_change:.2f}%)", help="The latest market price and the change since yesterday.")
            col2.metric("Signal Score", f"{signal_data['score']:.1f}", help="A calculated score from -3 to +3.\n\nPositive (>1.5) = BUY\nNegative (<-1.5) = SELL\nHigher/Lower means stronger signal.")
            col3.metric("RSI (14)", f"{signal_data['rsi']:.2f}", help="Relative Strength Index.\n\n< 30: Oversold (Potential Buy)\n> 70: Overbought (Potential Sell)")
            col4.metric("Trend (SMA 200)", signal_data['trend'], help="Compares price to the 200-day Average.\n\nUptrend = Good for buying.\nDowntrend = Dangerous for buying.")

            # --- Risk Management ---
            st.markdown("### 🛡️ Risk Management Recommendation")
            risk_col1, risk_col2, risk_col3 = st.columns(3)
            risk_col1.metric("Stop Loss", f"${signal_data['stop_loss']:.2f}", help="Exit price to limit your loss.\nCalculated as Price - 2x ATR.\nSell if price drops below this.")
            risk_col2.metric("Take Profit", f"${signal_data['take_profit']:.2f}", help="Target price to secure your profit.\nCalculated as Price + 3x ATR.\nSell if price rises to this.")
            risk_col3.metric("Volatility (ATR)", f"{signal_data['volatility_atr']:.2f}", help="Average True Range.\nMeasures how much the price moves in a day.\nHigh ATR = High Risk/Volatility.")

            # --- Backtesting ---
            with st.expander("🧪 Strategy Backtest (Past 2 Years)"):
                st.write("Simulating trading strategy on historical data...")
                # Fetch longer history for backtest
                df_hist = analyzer.get_data(ticker_to_analyze, period="2y", interval="1d")
                df_hist = analyzer.calculate_indicators(df_hist)
                results = analyzer.backtest_strategy(df_hist)
                
                if "error" in results:
                    st.warning(results['error'])
                else:
                    b_col1, b_col2, b_col3, b_col4 = st.columns(4)
                    roi_color = "green" if results['total_return'] > 0 else "red"
                    b_col1.markdown(f"**Total Return:** <span style='color:{roi_color}'>{results['total_return']:.2f}%</span>", unsafe_allow_html=True)
                    b_col2.metric("Win Rate", f"{results['win_rate']:.1f}%", help="Percentage of simulated trades that made a profit.")
                    b_col3.metric("Trades Executed", results['trades_count'], help="Total number of Buy/Sell actions taken during the 2-year simulation.")
                    b_col4.metric("Buy & Hold Return", f"{results['buy_hold_return']:.2f}%", help="Profit/Loss if you just bought once 2 years ago and never sold.")
                    
                    # Equity Curve
                    st.line_chart(results['equity_curve'])
                    st.caption("Equity curve starts at $10,000")

            # --- Visualizations ---
            
            # Create Subplots: Row 1 = Price, Row 2 = RSI, Row 3 = MACD
            fig = make_subplots(rows=3, cols=1, shared_xaxes=True, 
                                vertical_spacing=0.05, 
                                row_heights=[0.6, 0.2, 0.2],
                                subplot_titles=(f"{ticker_to_analyze} Price & Moving Averages", "RSI", "MACD"))

            # Candlestick
            fig.add_trace(go.Candlestick(x=df.index,
                                         open=df['Open'], high=df['High'],
                                         low=df['Low'], close=df['Close'],
                                         name="Price"), row=1, col=1)
            
            # Moving Averages
            if 'SMA_50' in df.columns:
                fig.add_trace(go.Scatter(x=df.index, y=df['SMA_50'], line=dict(color='orange', width=1), name="SMA 50"), row=1, col=1)
            if 'SMA_200' in df.columns:
                fig.add_trace(go.Scatter(x=df.index, y=df['SMA_200'], line=dict(color='blue', width=1), name="SMA 200"), row=1, col=1)
            if 'EMA_20' in df.columns:
                fig.add_trace(go.Scatter(x=df.index, y=df['EMA_20'], line=dict(color='cyan', width=1, dash='dot'), name="EMA 20"), row=1, col=1)

            # Bollinger Bands
            # Detect available columns
            bb_upper = 'BBU_20_2.0'
            bb_lower = 'BBL_20_2.0'
            
            if bb_upper not in df.columns and 'BBU_20_2.0_2.0' in df.columns:
                 bb_upper = 'BBU_20_2.0_2.0'
                 bb_lower = 'BBL_20_2.0_2.0'

            if bb_upper in df.columns:
                fig.add_trace(go.Scatter(x=df.index, y=df[bb_upper], line=dict(color='gray', width=0), showlegend=False), row=1, col=1)
                fig.add_trace(go.Scatter(x=df.index, y=df[bb_lower], line=dict(color='gray', width=0), fill='tonexty', fillcolor='rgba(200, 200, 200, 0.2)', name="Bollinger Bands"), row=1, col=1)

            # RSI
            fig.add_trace(go.Scatter(x=df.index, y=df['RSI'], line=dict(color='purple', width=2), name="RSI"), row=2, col=1)
            # Add 70/30 lines for RSI
            fig.add_shape(type="line", x0=df.index[0], x1=df.index[-1], y0=70, y1=70, line=dict(color="red", width=1, dash="dash"), row=2, col=1)
            fig.add_shape(type="line", x0=df.index[0], x1=df.index[-1], y0=30, y1=30, line=dict(color="green", width=1, dash="dash"), row=2, col=1)

            # MACD
            # Note: pandas_ta specific column names
            macd_col = 'MACD_12_26_9'
            signal_col = 'MACDs_12_26_9'
            hist_col = 'MACDh_12_26_9'
            
            if macd_col in df.columns:
                fig.add_trace(go.Scatter(x=df.index, y=df[macd_col], line=dict(color='blue', width=1), name="MACD"), row=3, col=1)
                fig.add_trace(go.Scatter(x=df.index, y=df[signal_col], line=dict(color='orange', width=1), name="Signal"), row=3, col=1)
                fig.add_trace(go.Bar(x=df.index, y=df[hist_col], name="Histogram"), row=3, col=1)

            fig.update_layout(xaxis_rangeslider_visible=False, height=800)
            st.plotly_chart(fig, use_container_width=True)

            # Analysis Details
            with st.expander("Detailed Analysis & Logic"):
                st.write(f"**Signal Score:** {signal_data['score']}")
                st.write("**Reasons:**")
                for reason in signal_data['reasons']:
                    st.write(f"- {reason}")
                
                st.info("Logic: Buy if RSI < 30 or MACD Bullish Crossover. Sell if RSI > 70 or MACD Bearish Crossover. Trend confirmation via SMA 200.")

            # Raw Data
            with st.expander("View Raw Data"):
                st.dataframe(df.sort_index(ascending=False))

# Footer
st.markdown("---")
st.caption("Disclaimer: This tool is for informational purposes only and does not constitute financial advice.")

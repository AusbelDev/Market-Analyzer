import yfinance as yf
import pandas as pd
import pandas_ta as ta

class MarketAnalyzer:
    def __init__(self):
        pass

    def get_data(self, ticker: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
        """
        Fetches historical market data for a given ticker.
        """
        try:
            ticker_obj = yf.Ticker(ticker)
            df = ticker_obj.history(period=period, interval=interval)
            
            if df.empty:
                return pd.DataFrame()
            
            # Ensure index is datetime
            df.index = pd.to_datetime(df.index)
            return df
        except Exception as e:
            print(f"Error fetching data for {ticker}: {e}")
            return pd.DataFrame()

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculates technical indicators: RSI, MACD, SMA, EMA, Bollinger Bands, ATR.
        """
        if df.empty:
            return df

        # Copy dataframe
        df = df.copy()

        # 1. RSI (14)
        df['RSI'] = ta.rsi(df['Close'], length=14)

        # 2. MACD (12, 26, 9)
        macd = ta.macd(df['Close'], fast=12, slow=26, signal=9)
        if macd is not None:
            df = pd.concat([df, macd], axis=1)

        # 3. Moving Averages
        df['SMA_50'] = ta.sma(df['Close'], length=50)
        df['SMA_200'] = ta.sma(df['Close'], length=200)
        df['EMA_20'] = ta.ema(df['Close'], length=20)

        # 4. Bollinger Bands (20, 2.0)
        bbands = ta.bbands(df['Close'], length=20, std=2.0)
        if bbands is not None:
            df = pd.concat([df, bbands], axis=1)
            # Standard names: BBL_20_2.0 (Lower), BBM_20_2.0 (Mid), BBU_20_2.0 (Upper)

        # 5. ATR (Average True Range) for Stop Loss calculation
        df['ATR'] = ta.atr(df['High'], df['Low'], df['Close'], length=14)

        # 6. Volume SMA (to detect volume spikes)
        df['Vol_SMA_20'] = ta.sma(df['Volume'], length=20)

        return df

    def backtest_strategy(self, df: pd.DataFrame, initial_capital: float = 10000.0) -> dict:
        """
        Simulates a trading strategy on historical data.
        Strategy: 
          - Buy when RSI < 30 OR (MACD Bullish Cross AND Price > SMA 200)
          - Sell when RSI > 70 OR MACD Bearish Cross
        """
        if df.empty or len(df) < 50:
            return {"error": "Not enough data"}

        cash = initial_capital
        position = 0 # Shares held
        trades = []
        equity_curve = []
        
        # MACD Column names
        macd_col = 'MACD_12_26_9'
        signal_col = 'MACDs_12_26_9'

        # Ensure columns exist
        required_cols = ['RSI', macd_col, signal_col, 'SMA_200', 'Close']
        if not all(col in df.columns for col in required_cols):
             return {"error": "Missing indicators for backtest"}

        for i in range(50, len(df)):
            # Current and Previous candle
            curr = df.iloc[i]
            prev = df.iloc[i-1]
            date = df.index[i]
            price = curr['Close']
            
            # Logic Inputs
            rsi = curr['RSI']
            macd_bullish = (prev[macd_col] <= prev[signal_col]) and (curr[macd_col] > curr[signal_col])
            macd_bearish = (prev[macd_col] >= prev[signal_col]) and (curr[macd_col] < curr[signal_col])
            trend_up = price > curr['SMA_200'] if not pd.isna(curr['SMA_200']) else False

            # Buy Signal
            if position == 0:
                # Conservative Entry: RSI Oversold OR (MACD Bullish Cross IN Uptrend)
                if (rsi < 30) or (macd_bullish and trend_up):
                    shares_to_buy = cash / price
                    cash -= shares_to_buy * price # Simplified (no fees)
                    position = shares_to_buy
                    trades.append({"type": "Buy", "price": price, "date": date})
            
            # Sell Signal
            elif position > 0:
                # Exit: RSI Overbought OR MACD Bearish Cross
                if (rsi > 70) or macd_bearish:
                    cash += position * price
                    position = 0
                    trades.append({"type": "Sell", "price": price, "date": date})

            # Record Equity (Cash + Holdings)
            current_equity = cash + (position * price)
            equity_curve.append(current_equity)

        # Finalize
        final_equity = cash + (position * df.iloc[-1]['Close'])
        total_return = ((final_equity - initial_capital) / initial_capital) * 100
        buy_hold_return = ((df.iloc[-1]['Close'] - df.iloc[50]['Close']) / df.iloc[50]['Close']) * 100
        
        # Calculate Win Rate
        winning_trades = 0
        total_closed_trades = 0
        for j in range(0, len(trades) - 1, 2): # Iterate pairs (Buy then Sell)
            buy_price = trades[j]['price']
            sell_price = trades[j+1]['price']
            if sell_price > buy_price:
                winning_trades += 1
            total_closed_trades += 1
        
        win_rate = (winning_trades / total_closed_trades * 100) if total_closed_trades > 0 else 0

        return {
            "initial_capital": initial_capital,
            "final_equity": final_equity,
            "total_return": total_return,
            "buy_hold_return": buy_hold_return,
            "trades_count": total_closed_trades,
            "win_rate": win_rate,
            "equity_curve": equity_curve
        }

    def get_latest_signal(self, df: pd.DataFrame) -> dict:
        """
        Analyzes the latest data point to generate a trading signal with enhanced logic.
        """
        if df.empty or len(df) < 50:
            return {"signal": "Neutral", "reason": "Insufficient Data"}

        latest = df.iloc[-1]
        prev = df.iloc[-2]
        
        # Column mappings
        macd_col = 'MACD_12_26_9'
        signal_col = 'MACDs_12_26_9'
        
        # Detect Bollinger Band columns (pandas-ta versions vary on naming)
        # We look for the standard ones, if not found, try the ones with extra suffix
        lower_band = 'BBL_20_2.0'
        upper_band = 'BBU_20_2.0'
        
        if lower_band not in df.columns and 'BBL_20_2.0_2.0' in df.columns:
            lower_band = 'BBL_20_2.0_2.0'
            upper_band = 'BBU_20_2.0_2.0'
        
        # Check columns
        if macd_col not in df.columns or lower_band not in df.columns:
             return {"signal": "Neutral", "reason": "Indicators not calculated"}

        # Extract values
        rsi = latest['RSI']
        price = latest['Close']
        atr = latest['ATR']
        vol = latest['Volume']
        vol_ma = latest['Vol_SMA_20']
        
        sma_200 = latest['SMA_200']
        trend = "Uptrend" if price > sma_200 else "Downtrend"
        
        # MACD Crossovers
        macd_bullish = (prev[macd_col] <= prev[signal_col]) and (latest[macd_col] > latest[signal_col])
        macd_bearish = (prev[macd_col] >= prev[signal_col]) and (latest[macd_col] < latest[signal_col])

        # Bollinger Band Touches
        bb_low_touch = price <= latest[lower_band]
        bb_high_touch = price >= latest[upper_band]

        # Volume Confirmation
        high_volume = vol > (vol_ma * 1.2) # Volume 20% above average

        signal = "Neutral"
        reasons = []
        score = 0

        # --- Buying Logic ---
        # Strong Buy: Oversold + Uptrend + Volume
        if rsi < 30:
            score += 2
            reasons.append("RSI Oversold (<30)")
        
        if macd_bullish:
            score += 2
            reasons.append("MACD Bullish Crossover")
        
        if bb_low_touch:
            score += 1
            reasons.append("Price touched Lower Bollinger Band (Potential Reversal)")

        if trend == "Uptrend":
            score += 1
            reasons.append("Price above 200 SMA (Long-term Uptrend)")

        if high_volume:
            score += 0.5
            reasons.append("High Volume detected")

        # --- Selling Logic ---
        if rsi > 70:
            score -= 2
            reasons.append("RSI Overbought (>70)")
            
        if macd_bearish:
            score -= 2
            reasons.append("MACD Bearish Crossover")
            
        if bb_high_touch:
            score -= 1
            reasons.append("Price touched Upper Bollinger Band")

        if trend == "Downtrend":
            score -= 1 # Penalty for buying in downtrend
            
        # Decision
        if score >= 3:
            signal = "Strong Buy"
        elif score >= 1.5:
            signal = "Buy"
        elif score <= -3:
            signal = "Strong Sell"
        elif score <= -1.5:
            signal = "Sell"
        else:
            signal = "Hold"

        # Risk Management (ATR)
        stop_loss = price - (2 * atr)
        take_profit = price + (3 * atr)

        return {
            "signal": signal,
            "score": score,
            "rsi": rsi,
            "trend": trend,
            "reasons": reasons,
            "current_price": price,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "volatility_atr": atr
        }

import sqlite3
import pandas as pd
import numpy as np
import os

DB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "trading.db"))
def compute_rsi(series, period=14):
    """Calcul du RSI en Pandas pur."""
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def compute_macd(series, fast=12, slow=26, signal=9):
    """Calcul du MACD en Pandas pur."""
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=signal, adjust=False).mean()
    macd_hist = macd - macd_signal
    return macd, macd_signal, macd_hist

def compute_technical_indicators():
    print("📈 Calcul des indicateurs techniques (Pandas natif) pour toutes les entreprises...")
    
    if not os.path.exists(DB_PATH):
        print(f"❌ Base de données introuvable : {DB_PATH}")
        return

    conn = sqlite3.connect(DB_PATH)
    
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='market_data_cleaned';")
        table_name = "market_data_cleaned" if cursor.fetchone() else "market_data"
        
        df_market = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
        
        if df_market.empty:
            print(f"⚠️ La table '{table_name}' est vide !")
            conn.close()
            return

        print(f"📥 {len(df_market)} lignes chargées depuis '{table_name}'.")

        # Conversion et tri chronologique
        df_market['timestamp'] = pd.to_datetime(df_market['timestamp'])
        df_market = df_market.sort_values(by=['ticker', 'timestamp']).reset_index(drop=True)

        processed_dfs = []
        tickers = df_market['ticker'].unique()
        print(f"⚙️ Calcul pour {len(tickers)} entreprises : {list(tickers)}")

        for ticker in tickers:
            df_ticker = df_market[df_market['ticker'] == ticker].copy()

            # A) Moyennes Mobiles (SMA & EMA)
            df_ticker['SMA_20'] = df_ticker['close'].rolling(window=20).mean()
            df_ticker['SMA_50'] = df_ticker['close'].rolling(window=50).mean()
            df_ticker['EMA_20'] = df_ticker['close'].ewm(span=20, adjust=False).mean()

            # B) RSI
            df_ticker['RSI_14'] = compute_rsi(df_ticker['close'], period=14)

            # C) MACD
            macd, macd_signal, macd_hist = compute_macd(df_ticker['close'])
            df_ticker['MACD_12_26_9'] = macd
            df_ticker['MACDs_12_26_9'] = macd_signal
            df_ticker['MACDh_12_26_9'] = macd_hist

            # D) Bandes de Bollinger
            rolling_std = df_ticker['close'].rolling(window=20).std()
            df_ticker['BBL_20_2_0'] = df_ticker['SMA_20'] - (rolling_std * 2)
            df_ticker['BBM_20_2_0'] = df_ticker['SMA_20']
            df_ticker['BBU_20_2_0'] = df_ticker['SMA_20'] + (rolling_std * 2)

            processed_dfs.append(df_ticker)

        df_final = pd.concat(processed_dfs, ignore_index=True)
        df_final['date'] = df_final['timestamp'].dt.strftime('%Y-%m-%d')

        # Aperçu des résultats
        print("\n🔍 Aperçu des résultats :")
        cols = ['timestamp', 'ticker', 'close', 'SMA_20', 'RSI_14', 'MACD_12_26_9']
        print(df_final[cols].tail().to_string(index=False))

        # Sauvegarde BDD
        df_final.to_sql("technical_indicators", conn, if_exists="replace", index=False)
        print(f"\n✅ Succès ! {len(df_final)} lignes enregistrées dans 'technical_indicators'.")

    except Exception as e:
        print(f"❌ Erreur : {e}")
    finally:
        conn.close()

if __name__ == "__main__":
    compute_technical_indicators()
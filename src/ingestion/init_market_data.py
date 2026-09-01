import os
import random
import re
import sqlite3
import uuid
import pandas as pd
import yfinance as yf
from datasets import load_dataset

DB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "trading.db"))
TICKERS = ["AAPL", "MSFT", "GOOGL", "NVDA", "TSLA"]

TICKER_KEYWORDS = {
    'AAPL': ['AAPL', 'APPLE', 'IPHONE', 'MACBOOK', 'TIM COOK', 'IOS'],
    'MSFT': ['MSFT', 'MICROSOFT', 'AZURE', 'WINDOWS', 'COPILOT', 'OPENAI'],
    'GOOGL': ['GOOGL', 'GOOG', 'GOOGLE', 'ALPHABET', 'SUNDAR PICHAI', 'YOUTUBE', 'GEMINI'],
    'NVDA': ['NVDA', 'NVIDIA', 'GEFORCE', 'JENSEN HUANG', 'GPU'],
    'TSLA': ['TSLA', 'TESLA', 'ELON MUSK', 'CYBERTRUCK', 'MODEL 3', 'MODEL Y', 'EV']
}


def create_constraints_if_not_exists(conn):
    """Crée les tables et les clés uniques pour éviter les doublons."""
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS market_data (
            timestamp TEXT,
            ticker TEXT,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume INTEGER,
            PRIMARY KEY (timestamp, ticker)
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS financial_news (
            news_id TEXT PRIMARY KEY,
            timestamp TEXT,
            headline TEXT,
            summary TEXT,
            ticker TEXT
        )
    """)
    conn.commit()


def assign_ticker_from_text(text):
    if not isinstance(text, str):
        return random.choice(TICKERS)
    
    text_upper = text.upper()
    for ticker, keywords in TICKER_KEYWORDS.items():
        for kw in keywords:
            if re.search(rf'\b{kw}\b', text_upper):
                return ticker
    return random.choice(TICKERS)


def generate_market_data_incremental(period="5y"):
    """Télécharge le marché et insère uniquement les nouvelles données (INSERT OR IGNORE)."""
    print("📈 Vérification et mise à jour des prix de marché via yfinance...")
    conn = sqlite3.connect(DB_PATH)
    create_constraints_if_not_exists(conn)
    cursor = conn.cursor()

    total_added = 0
    for ticker in TICKERS:
        data = yf.Ticker(ticker).history(period=period).reset_index()
        if not data.empty:
            df = pd.DataFrame({
                'timestamp': pd.to_datetime(data['Date']).dt.strftime('%Y-%m-%d %H:%M:%S'),
                'ticker': ticker,
                'open': data['Open'],
                'high': data['High'],
                'low': data['Low'],
                'close': data['Close'],
                'volume': data['Volume']
            })
            
            # Insertion incrémentale ligne par ligne sans écraser l'existant
            for _, row in df.iterrows():
                cursor.execute("""
                    INSERT OR IGNORE INTO market_data (timestamp, ticker, open, high, low, close, volume)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (row['timestamp'], row['ticker'], row['open'], row['high'], row['low'], row['close'], row['volume']))
                if cursor.rowcount > 0:
                    total_added += 1

    conn.commit()
    conn.close()
    print(f"✅ Market Data : {total_added} nouvelles séances insérées (historique préservé).")


def generate_news_data_incremental():
    """Télécharge les actualités Hugging Face et les insère sans doublons."""
    print("\n📰 Téléchargement des actualités Hugging Face...")
    conn = sqlite3.connect(DB_PATH)
    create_constraints_if_not_exists(conn)
    cursor = conn.cursor()

    try:
        dataset = load_dataset("zeroshot/twitter-financial-news-sentiment", split="train")
        df_hf = pd.DataFrame(dataset)
        df_hf['detected_ticker'] = df_hf['text'].apply(assign_ticker_from_text)
        
        df_news = pd.DataFrame({
            'news_id': [str(uuid.uuid4()) for _ in range(len(df_hf))],
            'timestamp': pd.date_range(end=pd.Timestamp.now(), periods=len(df_hf), freq='h').strftime('%Y-%m-%d %H:%M:%S'),
            'headline': df_hf['text'],
            'summary': df_hf['text'],
            'ticker': df_hf['detected_ticker']
        })

        added_news = 0
        for _, row in df_news.iterrows():
            cursor.execute("""
                INSERT OR IGNORE INTO financial_news (news_id, timestamp, headline, summary, ticker)
                VALUES (?, ?, ?, ?, ?)
            """, (row['news_id'], row['timestamp'], row['headline'], row['summary'], row['ticker']))
            if cursor.rowcount > 0:
                added_news += 1

        conn.commit()
        print(f"✅ Actualités : {added_news} news ajoutées à 'financial_news'.")

    except Exception as e:
        print(f"⚠️ Erreur lors du chargement Hugging Face : {e}")
        
    conn.close()


if __name__ == "__main__":
    if not os.path.exists(os.path.dirname(DB_PATH)):
        os.makedirs(os.path.dirname(DB_PATH))
        
    generate_market_data_incremental(period="5y")
    generate_news_data_incremental()
    print("\n🚀 Traitement incrémental terminé avec succès !")
import os
import time
import requests
import sqlite3
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("ALPHA_VANTAGE_API_KEY")
DB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "trading.db"))BASE_URL = "https://www.alphavantage.co/query"

def collect_news(ticker, limit=50):
    """Récupère les actualités récentes pour un ticker[cite: 1]."""
    print(f"📰 Récupération des actualités pour {ticker}...")
    params = {
        "function": "NEWS_SENTIMENT",
        "tickers": ticker,
        "limit": limit,
        "apikey": API_KEY
    }

    try:
        response = requests.get(BASE_URL, params=params, timeout=10)
        data = response.json()

        if "feed" not in data:
            print(f"⚠️ Aucune actualité disponible pour {ticker}.")
            return

        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()

        count = 0
        for article in data["feed"]:
            news_id = article.get("url")  # URL utilisée comme identifiant unique
            timestamp = article.get("time_published")
            headline = article.get("title")
            summary = article.get("summary")

            cursor.execute("""
                INSERT OR REPLACE INTO financial_news (news_id, timestamp, ticker, headline, summary)
                VALUES (?, ?, ?, ?, ?)
            """, (news_id, timestamp, ticker, headline, summary))
            count += 1

        conn.commit()
        conn.close()
        print(f"✅ {count} actualités enregistrées pour {ticker}.")

    except Exception as e:
        print(f"❌ Erreur lors de la collecte des news pour {ticker} : {e}")

if __name__ == "__main__":
    tickers = ["AAPL", "MSFT", "GOOGL", "NVDA", "TSLA"]
    for symbol in tickers:
        collect_news(symbol, limit=20)
        time.sleep(12)  # Pause anti-rate-limit[cite: 1]
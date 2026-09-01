import os
import time
import requests
import sqlite3
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("ALPHA_VANTAGE_API_KEY")
DB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "trading.db"))
BASE_URL = "https://www.alphavantage.co/query"

def fetch_with_retry(params, max_retries=3, delay=15):
    """Effectue la requête API avec gestion des erreurs et limites[cite: 1]."""
    for attempt in range(max_retries):
        try:
            response = requests.get(BASE_URL, params=params, timeout=10)
            data = response.json()
            
            # Gestion de la limite API Alpha Vantage
            if "Note" in data or "Information" in data:
                print(f"⚠️ Limite API atteinte, attente de {delay} secondes...")
                time.sleep(delay)
                continue
            
            return data
        except requests.exceptions.RequestException as e:
            print(f"❌ Erreur réseau (tentative {attempt + 1}/{max_retries}) : {e}")
            time.sleep(5)
    return None
def collect_company_overview(ticker):
    """Récupère le profil de l'entreprise."""
    print(f"ℹ️ Récupération du profil pour {ticker}...")
    params = {
        "function": "OVERVIEW",
        "symbol": ticker,
        "apikey": API_KEY
    }
    data = fetch_with_retry(params)
    if not data or "Symbol" not in data:
        return

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT OR REPLACE INTO company_overview (ticker, name, sector, industry, market_cap, description)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        data.get("Symbol"),
        data.get("Name"),
        data.get("Sector"),
        data.get("Industry"),
        float(data.get("MarketCapitalization", 0) or 0),
        data.get("Description")
    ))
    conn.commit()
    conn.close()
def collect_daily_prices(ticker):
    """Récupère les prix historiques journaliers pour un ticker[cite: 1]."""
    print(f"📥 Récupération des prix pour {ticker}...")
    params = {
        "function": "TIME_SERIES_DAILY",
        "symbol": ticker,
        "apikey": API_KEY,
        "outputsize": "compact"  # 'compact' = 100 derniers jours, 'full' = 20 ans
    }
    
    data = fetch_with_retry(params)
    if not data or "Time Series (Daily)" not in data:
        print(f"⚠️ Pas de données récupérées pour {ticker}.")
        return

    time_series = data["Time Series (Daily)"]
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    count = 0
    for date, metrics in time_series.items():
        cursor.execute("""
            INSERT OR REPLACE INTO market_data (timestamp, ticker, open, high, low, close, volume)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            date,
            ticker,
            float(metrics["1. open"]),
            float(metrics["2. high"]),
            float(metrics["3. low"]),
            float(metrics["4. close"]),
            int(metrics["5. volume"])
        ))
        count += 1

    conn.commit()
    conn.close()
    print(f"✅ {count} enregistrements insérés pour {ticker}.")

if __name__ == "__main__":
    tickers = ["AAPL", "MSFT", "GOOGL", "NVDA", "TSLA"]
    for symbol in tickers:
        collect_daily_prices(symbol)
        # Respect du quota d'API (ex: 5 appels/min pour la clé gratuite = 12s de pause)[cite: 1]
        time.sleep(12)
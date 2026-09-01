import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "trading.db")

def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Table pour les données de marché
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

    # Table pour les actualités financières
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS financial_news (
            news_id TEXT PRIMARY KEY,
            timestamp TEXT,
            ticker TEXT,
            headline TEXT,
            summary TEXT
        )
    """)

    conn.commit()
    conn.close()
    print("✅ Base de données SQLite initialisée avec succès.")
# Table pour les données intraday
cursor.execute("""
    CREATE TABLE IF NOT EXISTS market_intraday (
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

# Table pour le profil de l'entreprise
cursor.execute("""
    CREATE TABLE IF NOT EXISTS company_overview (
        ticker TEXT PRIMARY KEY,
        name TEXT,
        sector TEXT,
        industry TEXT,
        market_cap REAL,
        description TEXT
    )
""")
if __name__ == "__main__":
    init_db()
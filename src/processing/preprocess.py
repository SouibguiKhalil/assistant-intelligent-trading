import sqlite3
import pandas as pd
import re
import os

DB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "trading.db"))
def clean_text(text):
    """Nettoie le texte des actualités (HTML, espaces superflus)."""
    if not isinstance(text, str):
        return ""
    # Retirer les balises HTML
    text = re.sub(r'<[^>]+>', '', text)
    # Retirer les retours à la ligne et espaces multiples
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def preprocess_all():
    conn = sqlite3.connect(DB_PATH)
    print("🧹 Début du nettoyage des données...")

    # --- 1. Nettoyage des Prix Historiques ---
    try:
        df_market = pd.read_sql_query("SELECT * FROM market_data", conn)
        initial_market = len(df_market)
        
        # Nettoyage des valeurs nuls et doublons composites
        df_market = df_market.dropna()
        df_market = df_market.drop_duplicates(subset=['timestamp', 'ticker'])
        
        # Normalisation du timestamp
        df_market['timestamp'] = pd.to_datetime(df_market['timestamp'])
        df_market = df_market.sort_values(by=['ticker', 'timestamp'])
        
        # Sélection/Filtrage des colonnes selon le dictionnaire de données (Tableau 1)
        # Tableau 1: timestamp, ticker, close, volume
        cols_to_keep = [col for col in ['timestamp', 'ticker', 'close', 'volume'] if col in df_market.columns]
        df_market_cleaned = df_market[cols_to_keep]
        
        # Sauvegarde en BDD
        df_market_cleaned.to_sql("market_data_cleaned", conn, if_exists="replace", index=False)
        print(f"✅ Prix Historiques : {initial_market} ➔ {len(df_market_cleaned)} lignes conservées dans 'market_data_cleaned'.")
    except Exception as e:
        print(f"⚠️ Erreur lors du traitement des prix : {e}")

    # --- 2. Nettoyage des Actualités ---
    try:
        df_news = pd.read_sql_query("SELECT * FROM financial_news", conn)
        initial_news = len(df_news)
        
        # Nettoyage textuel (regex)
        df_news['headline'] = df_news['headline'].apply(clean_text)
        df_news['summary'] = df_news['summary'].apply(clean_text)
        
        # Suppression des résumés/titres vides et doublons d'articles
        df_news = df_news.replace("", pd.NA).dropna(subset=['headline', 'summary'])
        df_news = df_news.drop_duplicates(subset=['news_id'])
        
        # Standardisation robuste de la date (compatible Alpha Vantage, yfinance, RSS, HF)
        df_news['timestamp'] = pd.to_datetime(df_news['timestamp'], errors='coerce')
        df_news = df_news.dropna(subset=['timestamp'])
        
        # Tri dynamique (selon si le ticker est présent ou non)
        sort_cols = ['ticker', 'timestamp'] if 'ticker' in df_news.columns else ['timestamp']
        df_news = df_news.sort_values(by=sort_cols)

        # Sauvegarde en BDD selon le dictionnaire de données (Tableau 1)
        df_news.to_sql("financial_news_cleaned", conn, if_exists="replace", index=False)
        print(f"✅ Actualités : {initial_news} ➔ {len(df_news)} news conservées dans 'financial_news_cleaned'.")
    except Exception as e:
        print(f"⚠️ Erreur lors du traitement des news : {e}")

    conn.close()
    print("✨ Prétraitement terminé avec succès !")

if __name__ == "__main__":
    preprocess_all()
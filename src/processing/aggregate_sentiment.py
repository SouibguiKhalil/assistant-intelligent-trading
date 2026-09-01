import sqlite3
import pandas as pd
import os

# Chemin vers la base de données SQLite
DB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "trading.db"))
def aggregate_daily_sentiment():
    print("📊 Début de l'agrégation du sentiment quotidien par entreprise...")
    
    if not os.path.exists(DB_PATH):
        print(f"❌ Base de données introuvable à l'emplacement : {DB_PATH}")
        return

    conn = sqlite3.connect(DB_PATH)
    
    try:
        # 1. Chargement des données de sentiment générées par FinBERT
        df_news = pd.read_sql_query("SELECT * FROM financial_news_sentiment", conn)
        
        if df_news.empty:
            print("⚠️ La table 'financial_news_sentiment' est vide !")
            conn.close()
            return

        print(f"📥 {len(df_news)} articles chargés depuis 'financial_news_sentiment'.")

        # 2. Conversion et formatage de la date (YYYY-MM-DD)
        df_news['timestamp'] = pd.to_datetime(df_news['timestamp'], errors='coerce')
        df_news['date'] = df_news['timestamp'].dt.strftime('%Y-%m-%d')

        # Nettoyage des lignes avec dates absentes
        df_news = df_news.dropna(subset=['date'])

        # 3. Vérification de la présence de la colonne ticker
        group_cols = ['date', 'ticker'] if 'ticker' in df_news.columns else ['date']

        # 4. Agrégation des données par DATE et par TICKER
        df_daily = df_news.groupby(group_cols).agg(
            pos_score_mean=('pos_score', 'mean'),
            neg_score_mean=('neg_score', 'mean'),
            neu_score_mean=('neu_score', 'mean'),
            sentiment_score=('sentiment_score', 'mean'), # Score net moyen
            news_count=('headline', 'count')              # Volume d'actualités du jour
        ).reset_index()

        # Re-conversion en Datetime pour faciliter les jointures ultérieures
        df_daily['date'] = pd.to_datetime(df_daily['date'])

        # 5. Affichage d'un récapitulatif dans le terminal
        print("\n📈 Nombre de journées calculées par entreprise :")
        if 'ticker' in df_daily.columns:
            print(df_daily['ticker'].value_counts().to_string())
        
        # Aperçu des 5 premières lignes
        print("\n🔍 Aperçu des résultats agrégés :")
        print(df_daily.head().to_string(index=False))

        # 6. Sauvegarde dans la table SQLite 'daily_sentiment'
        df_daily.to_sql("daily_sentiment", conn, if_exists="replace", index=False)
        print(f"\n✅ Agrégation terminée ! {len(df_daily)} lignes enregistrées dans la table 'daily_sentiment'.")

    except Exception as e:
        print(f"❌ Erreur pendant l'agrégation : {e}")
        
    finally:
        conn.close()

if __name__ == "__main__":
    aggregate_daily_sentiment()
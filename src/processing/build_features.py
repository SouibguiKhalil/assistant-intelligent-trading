import sqlite3
import pandas as pd
import numpy as np
import os

DB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "trading.db"))
CSV_OUTPUT_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "enriched_features.csv"))

def build_features_pipeline():
    print("⚡ Démarrage du pipeline d'assemblage des Features (Build Features)...")
    
    if not os.path.exists(DB_PATH):
        print(f"❌ Base de données introuvable : {DB_PATH}")
        return

    conn = sqlite3.connect(DB_PATH)
    
    try:
        # 1. Chargement de la table des Indicateurs Techniques
        df_tech = pd.read_sql_query("SELECT * FROM technical_indicators", conn)
        if df_tech.empty:
            print("⚠️ La table 'technical_indicators' est vide. Calculez-la d'abord !")
            conn.close()
            return
        print(f"📥 {len(df_tech)} lignes chargées depuis 'technical_indicators'.")

        # 2. Chargement de la table du Sentiment Quotidien
        df_sent = pd.read_sql_query("SELECT * FROM daily_sentiment", conn)
        if df_sent.empty:
            print("⚠️ La table 'daily_sentiment' est vide. Calculez-la d'abord !")
            conn.close()
            return
        print(f"📥 {len(df_sent)} lignes chargées depuis 'daily_sentiment'.")

        # Formatage standard des clés d'alignement (date et ticker)
        df_tech['date'] = pd.to_datetime(df_tech['date']).dt.strftime('%Y-%m-%d')
        df_sent['date'] = pd.to_datetime(df_sent['date']).dt.strftime('%Y-%m-%d')
        
        df_tech['ticker'] = df_tech['ticker'].str.strip().str.upper()
        df_sent['ticker'] = df_sent['ticker'].str.strip().str.upper()

        # 3. Fusion Left Join (Données de marché comme référence temporelle)
        print("🔗 Fusion des séries temporelles boursières et des scores de sentiment...")
        df_enriched = pd.merge(
            df_tech,
            df_sent,
            on=['date', 'ticker'],
            how='left'
        )

        # 4. Traitement des valeurs manquantes (Imputation)
        # S'il n'y a pas eu d'actualité un jour donné pour un ticker :
        df_enriched['sentiment_score'] = df_enriched['sentiment_score'].fillna(0.0) # Sentiment Neutre
        df_enriched['pos_score_mean'] = df_enriched['pos_score_mean'].fillna(0.33)
        df_enriched['neg_score_mean'] = df_enriched['neg_score_mean'].fillna(0.33)
        df_enriched['neu_score_mean'] = df_enriched['neu_score_mean'].fillna(0.34)
        df_enriched['news_count'] = df_enriched['news_count'].fillna(0) # 0 article publié

        # Suppression des premières lignes sans indicateurs techniques (ex: SMA_50 a besoin de 50 jours)
        initial_len = len(df_enriched)
        df_enriched = df_enriched.dropna(subset=['SMA_50', 'RSI_14']).reset_index(drop=True)
        print(f"🧹 Nettoyage des périodes de chauffe : {initial_len - len(df_enriched)} lignes avec NaNs supprimées.")

        # 5. Résumé statistique et aperçu
        print(f"\n📊 Structure finale du Dataset Enrichi ({len(df_enriched)} lignes) :")
        tickers_present = df_enriched['ticker'].unique()
        print(f"  └─ Entreprises incluses : {list(tickers_present)}")
        
        cols_summary = ['date', 'ticker', 'close', 'RSI_14', 'MACD_12_26_9', 'sentiment_score', 'news_count']
        available_cols = [c for c in cols_summary if c in df_enriched.columns]
        print("\n🔍 Aperçu des données fusionnées :")
        print(df_enriched[available_cols].tail(10).to_string(index=False))

        # 6. Sauvegarde SQLite + CSV
        df_enriched.to_sql("dataset_enriched", conn, if_exists="replace", index=False)
        print("\n💾 Table SQLite 'dataset_enriched' mise à jour avec succès.")

        os.makedirs(os.path.dirname(CSV_OUTPUT_PATH), exist_ok=True)
        df_enriched.to_csv(CSV_OUTPUT_PATH, index=False)
        print(f"📄 Fichier CSV enregistré avec succès dans : {CSV_OUTPUT_PATH}")

    except Exception as e:
        print(f"❌ Erreur pendant la construction des features : {e}")
        
    finally:
        conn.close()

if __name__ == "__main__":
    build_features_pipeline()
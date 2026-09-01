import sqlite3
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

DB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "trading.db"))
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "reports", "figures")

def generate_phase2_visualizations():
    print("🎨 Génération des graphiques d'analyse pour la Phase 2...")

    if not os.path.exists(DB_PATH):
        print(f"❌ Base de données introuvable : {DB_PATH}")
        return

    # Création du dossier d'exportation pour les figures si inexistant
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)

    try:
        # 1. Chargement du dataset enrichi
        df = pd.read_sql_query("SELECT * FROM dataset_enriched", conn)

        if df.empty:
            print("⚠️ La table 'dataset_enriched' est vide. Exécutez 'build_features.py' d'abord !")
            conn.close()
            return

        df['date'] = pd.to_datetime(df['date'])
        sns.set_theme(style="whitegrid")

        # ---------------------------------------------------------
        # 📊 Figure 1 : Matrice de Corrélation (Sentiment vs Indicateurs)
        # ---------------------------------------------------------
        print(" └─ 1/3 Génération de la matrice de corrélation...")
        plt.figure(figsize=(10, 8))
        
        corr_cols = ['close', 'volume', 'sentiment_score', 'SMA_20', 'RSI_14', 'MACD_12_26_9', 'news_count']
        available_corr_cols = [col for col in corr_cols if col in df.columns]
        
        corr_matrix = df[available_corr_cols].corr()
        
        sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
        plt.title("Matrice de Corrélation : Indicateurs Techniques & Sentiment", fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        fig1_path = os.path.join(OUTPUT_DIR, "correlation_matrix.png")
        plt.savefig(fig1_path, dpi=300)
        plt.close()

        # ---------------------------------------------------------
        # 📊 Figure 2 : Distribution des Scores de Sentiment par Entreprise
        # ---------------------------------------------------------
        print(" └─ 2/3 Génération de la distribution du sentiment...")
        plt.figure(figsize=(12, 6))
        
        sns.boxplot(data=df, x='ticker', y='sentiment_score', palette="Set2")
        plt.axhline(0, color='red', linestyle='--', alpha=0.7, label='Sentiment Neutre (0.0)')
        
        plt.title("Distribution des Scores de Sentiment FinBERT par Entreprise", fontsize=14, fontweight='bold')
        plt.xlabel("Entreprise (Ticker)", fontsize=12)
        plt.ylabel("Score de Sentiment Net [-1, 1]", fontsize=12)
        plt.legend()
        plt.tight_layout()
        
        fig2_path = os.path.join(OUTPUT_DIR, "sentiment_distribution.png")
        plt.savefig(fig2_path, dpi=300)
        plt.close()

        # ---------------------------------------------------------
        # 📊 Figure 3 : Analyse Boursière & Sentiment dans le Temps (AAPL exemple)
        # ---------------------------------------------------------
        ticker_sample = "AAPL" if "AAPL" in df['ticker'].values else df['ticker'].iloc[0]
        print(f" └─ 3/3 Génération de l'analyse temporelle pour {ticker_sample}...")

        df_ticker = df[df['ticker'] == ticker_sample].sort_values('date')

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True, gridspec_kw={'height_ratios': [2, 1]})

        # Graphique du haut : Prix Close & SMA
        ax1.plot(df_ticker['date'], df_ticker['close'], label='Prix de Clôture (Close)', color='black', lw=1.5)
        if 'SMA_20' in df_ticker.columns:
            ax1.plot(df_ticker['date'], df_ticker['SMA_20'], label='SMA 20 Jours', color='blue', linestyle='--')
        if 'SMA_50' in df_ticker.columns:
            ax1.plot(df_ticker['date'], df_ticker['SMA_50'], label='SMA 50 Jours', color='orange', linestyle='--')
        
        ax1.set_title(f"Évolution des Cours et du Sentiment FinBERT - {ticker_sample}", fontsize=14, fontweight='bold')
        ax1.set_ylabel("Prix ($)", fontsize=12)
        ax1.legend(loc='upper left')

        # Graphique du bas : Barres de Sentiment
        colors = ['green' if s > 0 else 'red' for s in df_ticker['sentiment_score']]
        ax2.bar(df_ticker['date'], df_ticker['sentiment_score'], color=colors, alpha=0.6, width=1.5)
        ax2.axhline(0, color='black', linestyle='-', lw=0.8)
        ax2.set_ylabel("Score Sentiment", fontsize=12)
        ax2.set_xlabel("Date", fontsize=12)

        plt.tight_layout()
        fig3_path = os.path.join(OUTPUT_DIR, f"technical_analysis_{ticker_sample}.png")
        plt.savefig(fig3_path, dpi=300)
        plt.close()

        print(f"\n✅ Succès ! Les 3 graphiques ont été créés dans le dossier : {OUTPUT_DIR}")

    except Exception as e:
        print(f"❌ Erreur lors de la génération des visualisations : {e}")

    finally:
        conn.close()

if __name__ == "__main__":
    generate_phase2_visualizations()
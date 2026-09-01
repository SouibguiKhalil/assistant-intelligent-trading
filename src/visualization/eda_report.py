import sqlite3
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

DB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "trading.db"))
def generate_eda_report():
    conn = sqlite3.connect(DB_PATH)
    
    df_market = pd.read_sql_query("SELECT * FROM market_data_cleaned", conn)
    df_news = pd.read_sql_query("SELECT * FROM financial_news_cleaned", conn)
    conn.close()

    df_market['timestamp'] = pd.to_datetime(df_market['timestamp'])
    df_news['timestamp'] = pd.to_datetime(df_news['timestamp'])

    # Configuration du style
    sns.set_theme(style="darkgrid")
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))

    # Graphique 1 : Évolution des Prix de Clôture
    sns.lineplot(data=df_market, x="timestamp", y="close", hue="ticker", ax=axes[0], marker="o")
    axes[0].set_title("📈 Évolution des Prix de Clôture par Action (Market Data)", fontsize=14, fontweight="bold")
    axes[0].set_ylabel("Prix ($)")
    axes[0].set_xlabel("Date")

    # Graphique 2 : Volume d'actualités par Entreprise
    sns.countplot(data=df_news, x="ticker", palette="magma", ax=axes[1])
    axes[1].set_title("📰 Nombre d'Actualités Récupérées par Ticker", fontsize=14, fontweight="bold")
    axes[1].set_ylabel("Nombre d'articles")
    axes[1].set_xlabel("Ticker")

    plt.tight_layout()
    plt.savefig("eda_summary.png")
    print("📊 Rapport visuel enregistré sous 'eda_summary.png' !")
    plt.show()

if __name__ == "__main__":
    generate_eda_report()
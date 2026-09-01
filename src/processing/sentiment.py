import sqlite3
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import os

DB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "trading.db"))BATCH_SIZE = 32  # Pour éviter la saturation de la mémoire RAM/GPU

def run_sentiment_analysis():
    print("🤖 Chargement du modèle FinBERT...")
    tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
    model.eval()

    conn = sqlite3.connect(DB_PATH)
    
    # 1. Chargement de TOUTES les actualités (toutes entreprises confondues)
    df_news = pd.read_sql_query("SELECT * FROM financial_news_cleaned", conn)
    
    if df_news.empty:
        print("⚠️ La table 'financial_news_cleaned' est vide !")
        conn.close()
        return

    total_articles = len(df_news)
    
    # Vérification des tickers présents
    if 'ticker' in df_news.columns:
        tickers_list = df_news['ticker'].unique()
        print(f"📊 Analyse du sentiment pour {total_articles} articles sur {len(tickers_list)} entreprise(s) : {list(tickers_list)}")
    else:
        print(f"📊 Analyse du sentiment pour {total_articles} articles...")

    headlines = df_news['headline'].astype(str).tolist()
    pos_scores, neg_scores, neu_scores = [], [], []

    # 2. Inférence par BATCH sur l'intégralité des articles
    print("🚀 Démarrage du traitement par lots...")
    for i in range(0, total_articles, BATCH_SIZE):
        batch_texts = headlines[i:i + BATCH_SIZE]
        
        inputs = tokenizer(
            batch_texts, 
            padding=True, 
            truncation=True, 
            max_length=128, 
            return_tensors="pt"
        )
        
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)

        for prob in probs:
            pos_scores.append(prob[0].item())
            neg_scores.append(prob[1].item())
            neu_scores.append(prob[2].item())
            
        print(f"  └─ Avancement : {min(i + BATCH_SIZE, total_articles)} / {total_articles} articles", end="\r")

    print("\n✅ Analyse NLP terminée avec succès !")

    # 3. Insertion des scores de sentiment dans le DataFrame
    df_news['pos_score'] = pos_scores
    df_news['neg_score'] = neg_scores
    df_news['neu_score'] = neu_scores
    df_news['sentiment_score'] = df_news['pos_score'] - df_news['neg_score']

    # 4. Résumé statistique par entreprise
    if 'ticker' in df_news.columns:
        print("\n📈 Nombre d'articles analysés par entreprise :")
        print(df_news['ticker'].value_counts())

    # 5. Sauvegarde de TOUTES les entreprises dans la table
    df_news.to_sql("financial_news_sentiment", conn, if_exists="replace", index=False)
    conn.close()
    print("\n💾 Résultats globaux enregistrés dans la table 'financial_news_sentiment'.")

if __name__ == "__main__":
    run_sentiment_analysis()
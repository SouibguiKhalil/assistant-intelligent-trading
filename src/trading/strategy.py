import sqlite3
import pandas as pd
import numpy as np
import os

# Chemin dynamique vers la BDD dans data/
DB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "trading.db"))

def generate_trading_signals(df):
    """
    Génère des signaux de trading adaptatifs :
    - Utilise le Sentiment FinBERT comme filtre quand il est disponible (!= 0).
    - Se base uniquement sur les indicateurs techniques quand sentiment == 0.
    """
    signals = []
    
    for idx, row in df.iterrows():
        rsi = row.get('RSI_14', 50)
        sentiment = row.get('sentiment_score', 0.0)
        macd = row.get('MACD_12_26_9', 0)
        macd_signal = row.get('MACDs_12_26_9', 0)

        # Indicateurs fondamentaux de tendance
        tech_buy = (rsi < 45) and (macd > macd_signal)
        tech_sell = (rsi > 55) and (macd < macd_signal)

        # 🟢 Cas 1 : Journal avec actualité (Sentiment non nul)
        if sentiment != 0.0:
            if (rsi < 50 or macd > macd_signal) and sentiment > 0.05:
                signals.append(1)   # BUY (Confirmé par le sentiment positif)
            elif (rsi > 50 or macd < macd_signal) and sentiment < -0.05:
                signals.append(-1)  # SELL (Confirmé par le sentiment négatif)
            else:
                signals.append(0)   # HOLD

        # ⚪ Cas 2 : Journal sans actualité (Sentiment == 0.0) -> Approche 100% Technique
        else:
            if tech_buy:
                signals.append(1)   # BUY Technique
            elif tech_sell:
                signals.append(-1)  # SELL Technique
            else:
                signals.append(0)   # HOLD

    df['signal'] = signals
    return df

def run_strategy_pipeline():
    print("🤖 Génération des signaux de trading IA (Stratégie Adaptative)...")
    
    if not os.path.exists(DB_PATH):
        print(f"❌ Base de données introuvable : {DB_PATH}")
        return

    conn = sqlite3.connect(DB_PATH)
    
    try:
        df = pd.read_sql_query("SELECT * FROM dataset_enriched", conn)
        
        if df.empty:
            print("⚠️ La table 'dataset_enriched' est vide !")
            conn.close()
            return

        print(f"📥 {len(df)} lignes chargées depuis 'dataset_enriched'.")

        # Calcul des signaux
        df_signals = generate_trading_signals(df)

        # Récapitulatif
        print("\n📊 Répartition des nouveaux signaux générés :")
        signal_counts = df_signals['signal'].value_counts()
        print(f"  └─ ACHAT  (1)  : {signal_counts.get(1, 0)} séances")
        print(f"  └─ NEUTRE (0)  : {signal_counts.get(0, 0)} séances")
        print(f"  └─ VENTE  (-1) : {signal_counts.get(-1, 0)} séances")

        print("\n📈 Ventillation par entreprise :")
        print(pd.crosstab(df_signals['ticker'], df_signals['signal']))

        # Sauvegarde
        df_signals.to_sql("trading_signals", conn, if_exists="replace", index=False)
        print("\n✅ Table 'trading_signals' mise à jour avec succès.")

    except Exception as e:
        print(f"❌ Erreur lors de la génération : {e}")
        
    finally:
        conn.close()

if __name__ == "__main__":
    run_strategy_pipeline()
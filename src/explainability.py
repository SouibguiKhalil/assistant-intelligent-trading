import os
import sqlite3
from pathlib import Path
import pandas as pd


def get_db_path() -> Path:
    """Détermine le chemin absolu vers trading.db."""
    root_dir = Path(__file__).resolve().parent.parent
    if (root_dir / "data" / "trading.db").exists():
        return root_dir / "data" / "trading.db"
    return root_dir / "trading.db"


def build_explanation(row: pd.Series) -> str:
    """Génère une phrase explicative en langage naturel pour chaque décision de trading."""
    rec = row.get("recommendation", "HOLD")
    ticker = row.get("ticker", "N/A")
    sentiment = row.get("score_sentiment", 0.0)
    rsi = row.get("RSI_14", None)
    macd = row.get("MACD_12_26_9", None)
    close = row.get("close", 0.0)
    sma_20 = row.get("SMA_20", None)

    # 1. Analyse du sentiment NLP (FinBERT)
    if sentiment > 0.2:
        sent_text = f"sentiment fortement positif ({sentiment:+.2f})"
    elif sentiment < -0.2:
        sent_text = f"sentiment très négatif ({sentiment:+.2f})"
    else:
        sent_text = "sentiment plutôt neutre"

    # 2. Analyse du Momentum (RSI)
    if pd.notna(rsi):
        if rsi < 30:
            rsi_text = f"RSI en zone de survente ({rsi:.1f})"
        elif rsi > 70:
            rsi_text = f"RSI en zone de surachat ({rsi:.1f})"
        else:
            rsi_text = f"RSI neutre ({rsi:.1f})"
    else:
        rsi_text = "RSI indisponible"

    # 3. Analyse du MACD
    if pd.notna(macd):
        macd_text = (
            "dynamique haussière (MACD > 0)"
            if macd > 0
            else "dynamique baissière (MACD < 0)"
        )
    else:
        macd_text = "MACD indisponible"

    # 4. Assemblage du texte explicatif
    if rec == "BUY":
        rationale = (
            f"Signal d'ACHAT sur {ticker} (Prix: ${close:.2f}) : motivé par un {sent_text}, "
            f"un {rsi_text} et une {macd_text}."
        )
    elif rec == "SELL":
        rationale = (
            f"Signal de VENTE sur {ticker} (Prix: ${close:.2f}) : justifié par un {sent_text}, "
            f"un {rsi_text} et une {macd_text}."
        )
    else:  # HOLD
        rationale = (
            f"Recommandation CONSERVATION (HOLD) sur {ticker} (Prix: ${close:.2f}) : "
            f"signaux mixtes avec un {sent_text} et un {rsi_text}."
        )

    return rationale


def generate_and_save_explanations() -> pd.DataFrame:
    """Charge la table recommendations, génère les explications et met à jour la base."""
    db_path = get_db_path()
    conn = sqlite3.connect(db_path)

    # Lecture des recommandations existantes
    df = pd.read_sql("SELECT * FROM recommendations", conn)

    if df.empty:
        print(
            "⚠️ La table 'recommendations' est vide. Exécutez src/recommendation.py d'abord !"
        )
        conn.close()
        return df

    # Génération des explications
    df["explanation"] = df.apply(build_explanation, axis=1)

    # Sauvegarde de la table mise à jour
    df.to_sql("recommendations", conn, if_exists="replace", index=False)
    conn.close()

    print(
        f"✅ {len(df)} explications textuelles générées et sauvegardées dans 'recommendations'."
    )
    return df


if __name__ == "__main__":
    df_explained = generate_and_save_explanations()

    date_col = "date" if "date" in df_explained.columns else "timestamp"
    print("\n🔍 Aperçu des explications générées :")
    for _, row in df_explained.tail(5).iterrows():
        print(f"[{row[date_col]}] {row['explanation']}")
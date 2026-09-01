import os
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd


def get_db_path() -> Path:
    """Détermine le chemin absolu vers trading.db."""
    root_dir = Path(__file__).resolve().parent.parent
    if (root_dir / "data" / "trading.db").exists():
        return root_dir / "data" / "trading.db"
    return root_dir / "trading.db"


def compute_technical_score(row: pd.Series) -> float:
    """Combine RSI, MACD et Moyennes Mobiles en un score entre -1 et 1."""
    signals = []

    # 1. RSI (Momentum)
    if pd.notna(row.get("RSI_14")):
        if row["RSI_14"] < 30:
            signals.append(1.0)  # Survente -> Achat
        elif row["RSI_14"] > 70:
            signals.append(-1.0)  # Surachat -> Vente
        else:
            signals.append(0.0)

    # 2. Moyennes Mobiles (Tendance)
    if (
        pd.notna(row.get("close"))
        and pd.notna(row.get("SMA_20"))
        and pd.notna(row.get("SMA_50"))
    ):
        if row["close"] > row["SMA_20"] > row["SMA_50"]:
            signals.append(1.0)
        elif row["close"] < row["SMA_20"] < row["SMA_50"]:
            signals.append(-1.0)
        else:
            signals.append(0.0)

    # 3. MACD
    if pd.notna(row.get("MACD_12_26_9")):
        signals.append(1.0 if row["MACD_12_26_9"] > 0 else -1.0)

    return float(np.mean(signals)) if signals else 0.0


def generate_recommendations(
    df: pd.DataFrame,
    w_sent: float = 0.4,
    w_tech: float = 0.6,
    buy_threshold: float = 0.35,
    sell_threshold: float = -0.35,
) -> pd.DataFrame:
    """Génère les scores composites et les décisions BUY / HOLD / SELL."""
    df_rec = df.copy()

    df_rec["score_sentiment"] = df_rec["sentiment_score"].fillna(0.0)
    df_rec["score_technique"] = df_rec.apply(compute_technical_score, axis=1)
    df_rec["score_global"] = (w_sent * df_rec["score_sentiment"]) + (
        w_tech * df_rec["score_technique"]
    )

    conditions = [
        df_rec["score_global"] >= buy_threshold,
        df_rec["score_global"] <= sell_threshold,
    ]
    df_rec["recommendation"] = np.select(
        conditions, ["BUY", "SELL"], default="HOLD"
    )

    return df_rec


def load_data_and_run() -> pd.DataFrame:
    db_path = get_db_path()
    conn = sqlite3.connect(db_path)

    # Chargement dynamique quelle que soit la variante du nom de la colonne de date
    df = pd.read_sql("SELECT * FROM dataset_enriched", conn)

    date_col = "date" if "date" in df.columns else "timestamp"
    df = df.sort_values(by=[date_col, "ticker"]).reset_index(drop=True)

    df_results = generate_recommendations(df)

    # Sauvegarde des résultats dans la base de données SQLite
    df_results.to_sql("recommendations", conn, if_exists="replace", index=False)
    conn.close()

    print(f"✅ {len(df_results)} recommandations générées et sauvegardées.")
    return df_results, date_col


if __name__ == "__main__":
    df_rec, date_col = load_data_and_run()

    # Statistiques globales
    print("\n📊 Répartition globale des recommandations :")
    print(df_rec["recommendation"].value_counts())

    print("\n📅 Nombre de jours traités par actif :")
    print(df_rec.groupby("ticker")[date_col].nunique())

    # Aperçu des 10 dernières lignes
    cols_display = [
        date_col,
        "ticker",
        "close",
        "score_sentiment",
        "score_technique",
        "score_global",
        "recommendation",
    ]
    print("\n🔍 Aperçu des 10 derniers signaux :")
    print(df_rec[cols_display].tail(10).to_string(index=False))
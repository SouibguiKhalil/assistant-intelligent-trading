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


def run_backtest(initial_capital: float = 10000.0) -> tuple[pd.DataFrame, dict]:
    """Simule la stratégie de trading basée sur les signaux BUY/SELL/HOLD."""
    db_path = get_db_path()
    conn = sqlite3.connect(db_path)

    df = pd.read_sql(
        "SELECT * FROM recommendations ORDER BY date, ticker", conn
    )
    conn.close()

    date_col = "date" if "date" in df.columns else "timestamp"
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(by=[date_col, "ticker"]).reset_index(drop=True)

    # Calcul des rendements quotidiens des actifs
    df["asset_return"] = df.groupby("ticker")["close"].pct_change().fillna(0.0)

    # Signal décalé d'un jour pour éviter le biais d'anticipation (Look-ahead bias)
    # Le signal généré à la clôture t est exécuté pour la journée t+1
    df["signal"] = df.groupby("ticker")["recommendation"].shift(1)

    # Mappage des positions : BUY = +1, SELL = -1 (ou 0 pour cash), HOLD = 0
    position_map = {"BUY": 1.0, "SELL": -1.0, "HOLD": 0.0}
    df["position"] = df["signal"].map(position_map).fillna(0.0)

    # Rendement de la stratégie par ligne
    df["strategy_return"] = df["position"] * df["asset_return"]

    # Rendement global du portefeuille par date
    portfolio = df.groupby(date_col).agg(
        strategy_return=("strategy_return", "mean"),
        market_return=("asset_return", "mean"),
    )

    portfolio["cum_strategy_return"] = (
        1 + portfolio["strategy_return"]
    ).cumprod()
    portfolio["cum_market_return"] = (1 + portfolio["market_return"]).cumprod()

    portfolio["portfolio_value"] = (
        initial_capital * portfolio["cum_strategy_return"]
    )

    # 1. Rendement Total
    total_strat_return = portfolio["cum_strategy_return"].iloc[-1] - 1
    total_market_return = portfolio["cum_market_return"].iloc[-1] - 1

    # 2. Maximum Drawdown (Perte maximale maximale depuis le sommet)
    rolling_max = portfolio["portfolio_value"].cummax()
    drawdown = (portfolio["portfolio_value"] - rolling_max) / rolling_max
    max_drawdown = drawdown.min()

    # 3. Ratio de Sharpe (annualisé, taux sans risque à 0%)
    mean_daily_ret = portfolio["strategy_return"].mean()
    std_daily_ret = portfolio["strategy_return"].std()
    sharpe_ratio = (
        (mean_daily_ret / std_daily_ret * np.sqrt(252))
        if std_daily_ret > 0
        else 0.0
    )

    # 4. Win Rate (Taux de réussite des journées positives)
    active_days = portfolio[portfolio["strategy_return"] != 0]
    win_rate = (
        (active_days["strategy_return"] > 0).mean()
        if len(active_days) > 0
        else 0.0
    )

    metrics = {
        "Capital Initial": f"${initial_capital:,.2f}",
        "Valeur Finale Portefeuille": f"${portfolio['portfolio_value'].iloc[-1]:,.2f}",
        "Rendement Stratégie": f"{total_strat_return * 100:.2f}%",
        "Rendement Market (Buy & Hold)": f"{total_market_return * 100:.2f}%",
        "Taux de Réussite (Win Rate)": f"{win_rate * 100:.2f}%",
        "Ratio de Sharpe": f"{sharpe_ratio:.2f}",
        "Maximum Drawdown": f"{max_drawdown * 100:.2f}%",
    }

    return portfolio, metrics


if __name__ == "__main__":
    portfolio_res, metrics_res = run_backtest()

    print("==========================================")
    print("📈 RÉSULTATS DU BACKTESTING (PHASE 3)")
    print("==========================================")
    for k, v in metrics_res.items():
        print(f" • {k:<30} : {v}")
    print("==========================================")
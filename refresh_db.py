"""Refresh SQLite market, technical and financial-news data incrementally."""

import logging
import os
import sqlite3
import time
from datetime import datetime

import pandas as pd
import requests
from dotenv import load_dotenv


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "data", "trading.db")
TICKERS = ["AAPL", "TSLA", "NVDA", "MSFT", "GOOGL"]
BASE_URL = "https://www.alphavantage.co/query"
API_DELAY_SECONDS = 12
REQUEST_TIMEOUT_SECONDS = 30


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def ensure_schema(connection):
    """Create only missing tables; never replace an existing table."""
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS market_data (
            timestamp TEXT NOT NULL,
            ticker TEXT NOT NULL,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume INTEGER,
            PRIMARY KEY (timestamp, ticker)
        );
        CREATE TABLE IF NOT EXISTS financial_news (
            news_id TEXT PRIMARY KEY,
            timestamp TEXT,
            ticker TEXT,
            headline TEXT,
            summary TEXT
        );
        CREATE TABLE IF NOT EXISTS technical_indicators (
            timestamp TEXT NOT NULL,
            ticker TEXT NOT NULL,
            close REAL,
            volume INTEGER,
            RSI_14 REAL,
            SMA_20 REAL,
            SMA_50 REAL,
            MACD_12_26_9 REAL,
            MACDs_12_26_9 REAL,
            MACDh_12_26_9 REAL,
            PRIMARY KEY (timestamp, ticker)
        );
        """
    )
    existing_columns = {
        row[1] for row in connection.execute("PRAGMA table_info(technical_indicators)")
    }
    for column in (
        "RSI_14", "SMA_20", "SMA_50", "MACD_12_26_9",
        "MACDs_12_26_9", "MACDh_12_26_9",
    ):
        if column not in existing_columns:
            connection.execute(f"ALTER TABLE technical_indicators ADD COLUMN {column} REAL")
    connection.commit()


def latest_timestamps(connection, table, timestamp_column="timestamp"):
    """Return the latest timestamp per ticker, without assuming a non-empty table."""
    exists = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
    ).fetchone()
    if not exists:
        return {}
    rows = connection.execute(
        f"SELECT ticker, MAX({timestamp_column}) FROM {table} "
        "WHERE ticker IS NOT NULL GROUP BY ticker"
    ).fetchall()
    return {ticker: timestamp for ticker, timestamp in rows if timestamp}


def request_alpha_vantage(params, api_key):
    response = requests.get(
        BASE_URL,
        params={**params, "apikey": api_key},
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    payload = response.json()
    if "Note" in payload or "Information" in payload:
        raise RuntimeError(payload.get("Note", payload.get("Information")))
    return payload


def collect_market_data(connection, api_key, last_market):
    inserted = 0
    for index, ticker in enumerate(TICKERS):
        if index:
            time.sleep(API_DELAY_SECONDS)
        logger.info("Collecte OHLCV %s", ticker)
        try:
            payload = request_alpha_vantage(
                {
                    "function": "TIME_SERIES_DAILY",
                    "symbol": ticker,
                    "outputsize": "compact",
                },
                api_key,
            )
            series = payload.get("Time Series (Daily)", {})
            cutoff = last_market.get(ticker)
            rows = [
                (
                    date,
                    ticker,
                    float(values["1. open"]),
                    float(values["2. high"]),
                    float(values["3. low"]),
                    float(values["4. close"]),
                    int(values["5. volume"]),
                )
                for date, values in series.items()
                if cutoff is None or date > cutoff
            ]
            before = connection.total_changes
            connection.executemany(
                """INSERT OR IGNORE INTO market_data
                (timestamp, ticker, open, high, low, close, volume)
                SELECT ?, ?, ?, ?, ?, ?, ?
                WHERE NOT EXISTS (
                    SELECT 1 FROM market_data WHERE timestamp = ? AND ticker = ?
                )""",
                [row + (row[0], row[1]) for row in rows],
            )
            inserted += connection.total_changes - before
            connection.commit()
            logger.info("%s: %d nouvelles lignes OHLCV candidates", ticker, len(rows))
        except (KeyError, ValueError, requests.RequestException, RuntimeError) as error:
            logger.error("Collecte marché %s échouée: %s", ticker, error)
    return inserted


def collect_news(connection, api_key, last_news):
    inserted = 0
    for index, ticker in enumerate(TICKERS):
        if index:
            time.sleep(API_DELAY_SECONDS)
        params = {"function": "NEWS_SENTIMENT", "tickers": ticker, "limit": 50}
        cutoff = last_news.get(ticker)
        if cutoff:
            try:
                date = datetime.fromisoformat(cutoff.replace("Z", "+00:00"))
                params["time_from"] = date.strftime("%Y%m%dT%H%M")
            except ValueError:
                logger.warning("Timestamp news ignoré pour %s: %s", ticker, cutoff)
        try:
            payload = request_alpha_vantage(params, api_key)
            rows = [
                (
                    article.get("url"),
                    article.get("time_published"),
                    ticker,
                    article.get("title"),
                    article.get("summary"),
                )
                for article in payload.get("feed", [])
                if article.get("url")
                and (cutoff is None or (article.get("time_published") or "") > cutoff)
            ]
            before = connection.total_changes
            connection.executemany(
                """INSERT OR IGNORE INTO financial_news
                (news_id, timestamp, ticker, headline, summary)
                SELECT ?, ?, ?, ?, ?
                WHERE NOT EXISTS (
                    SELECT 1 FROM financial_news WHERE news_id = ?
                )""",
                [row + (row[0],) for row in rows],
            )
            inserted += connection.total_changes - before
            connection.commit()
            logger.info("%s: %d nouvelles actualités candidates", ticker, len(rows))
        except (requests.RequestException, RuntimeError) as error:
            logger.error("Collecte news %s échouée: %s", ticker, error)
    return inserted


def refresh_technical_indicators(connection):
    market = pd.read_sql_query(
        "SELECT timestamp, ticker, close, volume FROM market_data", connection
    )
    if market.empty:
        return 0
    market["timestamp"] = pd.to_datetime(market["timestamp"])
    market = market.sort_values(["ticker", "timestamp"])
    frames = []
    for ticker, frame in market.groupby("ticker", sort=False):
        frame = frame.copy()
        close = frame["close"]
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
        frame["RSI_14"] = 100 - (100 / (1 + gain / loss))
        frame["SMA_20"] = close.rolling(20).mean()
        frame["SMA_50"] = close.rolling(50).mean()
        fast = close.ewm(span=12, adjust=False).mean()
        slow = close.ewm(span=26, adjust=False).mean()
        frame["MACD_12_26_9"] = fast - slow
        frame["MACDs_12_26_9"] = frame["MACD_12_26_9"].ewm(span=9, adjust=False).mean()
        frame["MACDh_12_26_9"] = frame["MACD_12_26_9"] - frame["MACDs_12_26_9"]
        frames.append(frame)

    indicator_columns = [
        "timestamp", "ticker", "close", "volume", "RSI_14", "SMA_20", "SMA_50",
        "MACD_12_26_9", "MACDs_12_26_9", "MACDh_12_26_9",
    ]
    indicators = pd.concat(frames)[indicator_columns].copy()
    indicators["timestamp"] = indicators["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    rows = [
        tuple(None if pd.isna(value) else value for value in row)
        for row in indicators.itertuples(index=False, name=None)
    ]
    before = connection.total_changes
    placeholders = ", ".join("?" for _ in indicator_columns)
    connection.executemany(
        f"INSERT OR IGNORE INTO technical_indicators ({', '.join(indicator_columns)}) "
        f"SELECT {placeholders} WHERE NOT EXISTS ("
        "SELECT 1 FROM technical_indicators WHERE timestamp = ? AND ticker = ?)",
        [row + (row[0], row[1]) for row in rows],
    )
    connection.commit()
    return connection.total_changes - before


def main():
    load_dotenv()
    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")
    if not api_key:
        raise RuntimeError("ALPHA_VANTAGE_API_KEY est absente du fichier .env")

    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with sqlite3.connect(DB_PATH) as connection:
        ensure_schema(connection)
        last_market = latest_timestamps(connection, "market_data")
        last_news = latest_timestamps(connection, "financial_news")
        last_technical = latest_timestamps(connection, "technical_indicators")
        logger.info("Derniers timestamps: marché=%s, news=%s, indicateurs=%s", last_market, last_news, last_technical)

        market_added = collect_market_data(connection, api_key, last_market)
        technical_added = refresh_technical_indicators(connection)
        time.sleep(API_DELAY_SECONDS)
        news_added = collect_news(connection, api_key, last_news)
        logger.info(
            "Rafraîchissement terminé: %d marché, %d indicateurs, %d actualités ajoutés.",
            market_added,
            technical_added,
            news_added,
        )
        logger.info("Historique préservé: INSERT OR IGNORE utilisé, aucune ligne existante modifiée.")


if __name__ == "__main__":
    main()
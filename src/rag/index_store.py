import shutil
import sqlite3
from pathlib import Path
import chromadb
from langchain_huggingface import HuggingFaceEmbeddings
import pandas as pd

# 1. Localisation dynamique du projet et recherche de la base
BASE_DIR = Path(__file__).resolve().parent.parent.parent

possible_paths = [
    BASE_DIR / "data" / "trading.db",
    BASE_DIR / "trading.db",
    BASE_DIR / "src" / "database" / "trading.db",
]

DB_PATH = next((path for path in possible_paths if path.exists()), None)

if not DB_PATH:
    raise FileNotFoundError(
        f"❌ Impossible de trouver 'trading.db' !\n"
        f"Vérifiez que votre base se trouve bien dans l'un de ces dossiers :\n"
        f" - {BASE_DIR / 'data' / 'trading.db'}\n"
        f" - {BASE_DIR / 'trading.db'}"
    )

print(f"✅ Base SQLite trouvée : {DB_PATH}")
CHROMA_PATH = Path("C:/tmp/chroma_db")


def load_data_from_sqlite():
    # Connexion sécurisée en lecture seule pour éviter toute création parasite
    conn = sqlite3.connect(f"file:{DB_PATH.resolve()}?mode=ro", uri=True)
    texts, metadatas, ids = [], [], []
    doc_id = 0

    # 1. Recommandations
    try:
        df_rec = pd.read_sql(
            "SELECT ticker, date, recommendation, explanation FROM"
            " recommendations",
            conn,
        )
        for _, row in df_rec.iterrows():
            if pd.notna(row["explanation"]):
                texts.append(str(row["explanation"]))
                metadatas.append({
                    "source": "recommendation",
                    "ticker": str(row.get("ticker", "UNKNOWN")),
                    "date": str(row.get("date", "N/A")),
                    "recommendation": str(row.get("recommendation", "HOLD")),
                })
                ids.append(f"rec_{doc_id}")
                doc_id += 1
    except Exception as e:
        print(f"[WARN] Erreur recommandations : {e}")

    # 2. Actualités
    try:
        df_news = pd.read_sql("SELECT * FROM financial_news_cleaned", conn)
        text_col = (
            "summary" if "summary" in df_news.columns else df_news.columns[1]
        )
        for _, row in df_news.iterrows():
            title_text = row.get("title", row.get("headline", "News"))
            texts.append(f"Titre: {title_text}\nContenu: {row[text_col]}")
            metadatas.append({
                "source": "news",
                "ticker": str(row.get("ticker", "GLOBAL")),
                "date": str(row.get("date", "N/A")),
            })
            ids.append(f"news_{doc_id}")
            doc_id += 1
    except Exception as e:
        print(f"[INFO] Table news non chargée : {e}")

    conn.close()
    return texts, metadatas, ids


def build_vector_store():
    print("Nettoyage de l'ancienne base vectorielle...")
    if CHROMA_PATH.exists():
        shutil.rmtree(CHROMA_PATH)

    print("Chargement des données SQLite...")
    texts, metadatas, ids = load_data_from_sqlite()

    if not texts:
        print("[ERROR] Aucun document trouvé dans la base.")
        return

    print(f"Indexation de {len(texts)} documents dans ChromaDB...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    client = chromadb.PersistentClient(path=str(CHROMA_PATH.resolve()))
    collection = client.get_or_create_collection(name="trading_rag")

    batch_size = 500
    total = len(texts)

    for i in range(0, total, batch_size):
        batch_texts = texts[i : i + batch_size]
        batch_meta = metadatas[i : i + batch_size]
        batch_ids = ids[i : i + batch_size]

        batch_embeddings = embeddings.embed_documents(batch_texts)

        collection.add(
            documents=batch_texts,
            embeddings=batch_embeddings,
            metadatas=batch_meta,
            ids=batch_ids,
        )
        print(
            f"  -> Lot {i // batch_size + 1} / {(total - 1) // batch_size + 1}"
            " inséré."
        )

    print(f"\nIndexation terminée avec succès dans '{CHROMA_PATH}' !")


if __name__ == "__main__":
    build_vector_store()
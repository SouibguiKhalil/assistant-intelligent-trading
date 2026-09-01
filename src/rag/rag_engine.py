import io
from pathlib import Path
import uuid
import chromadb
from langchain_huggingface import HuggingFaceEmbeddings
from pypdf import PdfReader

CHROMA_PATH = Path("C:/tmp/chroma_db")


class RAGEngine:

    def __init__(self):
        self.embedding_fn = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2"
        )
        self.client = chromadb.PersistentClient(
            path=str(CHROMA_PATH.resolve())
        )
        self.collection = self.client.get_collection(name="trading_rag")

    def search_context(
        self, query: str, top_k: int = 3, ticker: str = None
    ) -> list[dict]:
        query_vector = self.embedding_fn.embed_query(query)

        where_clause = None
        if ticker and ticker.strip():
            ticker_clean = ticker.strip().upper()
            where_clause = {
                "$or": [{"ticker": ticker_clean}, {"ticker": "GLOBAL"}]
            }

        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=top_k,
            where=where_clause,
            include=["documents", "metadatas", "distances"],
        )

        extracted_docs = []
        if results and results.get("documents") and results["documents"][0]:
            documents = results["documents"][0]
            metadatas = (
                results["metadatas"][0]
                if results.get("metadatas")
                else [{}] * len(documents)
            )
            distances = (
                results["distances"][0]
                if results.get("distances")
                else [0.0] * len(documents)
            )

            for doc, meta, dist in zip(documents, metadatas, distances):
                extracted_docs.append({
                    "content": doc,
                    "metadata": meta,
                    "distance": round(dist, 4),
                })

        return extracted_docs

    def build_rag_payload(
        self,
        query: str,
        top_k: int = 3,
        ticker: str = None,
        quant_data: dict = None,
    ) -> dict:
        """Combine le contexte textuel (RAG) et les indicateurs techniques (Quant)."""
        docs = self.search_context(query, top_k=top_k, ticker=ticker)

        # 1. Formatage du contexte RAG (Textuel)
        if docs:
            context_text = "\n\n---\n\n".join([
                (
                    f"[Source: {d['metadata'].get('source', 'N/A')} | Ticker:"
                    f" {d['metadata'].get('ticker', 'N/A')} | Date:"
                    f" {d['metadata'].get('date', 'N/A')}]\n{d['content']}"
                )
                for d in docs
            ])
        else:
            context_text = "Aucun document textuel trouvé dans la base."

        # 2. Formatage des métriques Quant (Techniques)
        quant_text = "Données techniques non fournies."
        if quant_data:
            quant_text = f"""
- Prix Actuel : ${quant_data.get('price', 'N/A')} (Variation: {quant_data.get('change', 'N/A')})
- RSI (14) : {quant_data.get('rsi', 'N/A')} ({quant_data.get('rsi_status', 'N/A')})
- Signal Algo : {quant_data.get('algo_signal', 'N/A')}
"""

        # 3. Construction du Prompt Synthétique 360°
        prompt = f"""Tu es un analyste senior spécialisé en stratégie de trading hybride (RAG + Analyse Technique).
Rédige une réponse synthétique à 360° en combinant les indicateurs techniques temps réel et le contexte documentaire disponible.

--- INDICATEURS TECHNIQUES EN TEMPS RÉEL ({ticker.upper() if ticker else 'GLOBAL'}) ---
{quant_text}

--- CONTEXTE DOCUMENTAIRE ET ACTUALITÉS (RAG) ---
{context_text}

--- QUESTION DE L'UTILISATEUR ---
{query}

--- CONSIGNES DE RÉPONSE ---
1. Propose une vue synthétique à 360° articulée ainsi :
   - **Analyse Quantitative** : Interprète le Prix, le RSI et le Signal Algo.
   - **Analyse Qualitative (RAG)** : Résume les points clés issus des news et recommandations.
   - **Synthèse & Conclusion** : Conclus avec une recommandation cohérente (Achat, Vente ou Conservation).
2. Si le contexte RAG est insuffisant, appuie-toi sur les indicateurs techniques en le précisant clairement.

Réponse :"""

        return {"query": query, "prompt": prompt, "sources": docs}

    def add_document_from_file(
        self, file_bytes: bytes, filename: str, ticker: str
    ) -> int:
        """Extrait le texte d'un fichier (PDF, TXT, CSV), le découpe et l'ajoute dans ChromaDB."""
        text = ""

        # 1. Extraction du texte selon le format
        if filename.lower().endswith(".pdf"):
            pdf_reader = PdfReader(io.BytesIO(file_bytes))
            for page in pdf_reader.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + "\n"
        elif filename.lower().endswith((".txt", ".csv")):
            text = file_bytes.decode("utf-8", errors="ignore")
        else:
            raise ValueError(
                "Format de fichier non supporté (utilisez PDF, TXT ou CSV)."
            )

        if not text.strip():
            raise ValueError(
                "Le fichier est vide ou le texte n'a pas pu être extrait."
            )

        # 2. Découpage en chunks (taille ~500 caractères avec chevauchement)
        chunk_size = 500
        overlap = 50
        chunks = []
        for i in range(0, len(text), chunk_size - overlap):
            chunks.append(text[i : i + chunk_size])

        # 3. Vectorisation et insertion dans ChromaDB
        documents = []
        metadatas = []
        ids = []

        for idx, chunk in enumerate(chunks):
            documents.append(chunk)
            metadatas.append({
                "ticker": ticker.upper(),
                "source": f"Upload UI: {filename}",
                "chunk_id": idx,
            })
            ids.append(str(uuid.uuid4()))

        embeddings = self.embedding_fn.embed_documents(documents)
        self.collection.add(
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids,
        )

        return len(chunks)
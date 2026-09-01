import logging
import os

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from src.rag.rag_engine import RAGEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
load_dotenv()

app = FastAPI()
rag_engine = RAGEngine()

# Initialisation de la clé API Google Gemini
gemini_key = os.environ.get("GEMINI_API_KEY")
if not gemini_key or not gemini_key.strip():
    logging.warning(
        "GEMINI_API_KEY est manquante ou vide dans l'environnement. "
        "L'appel LLM sera désactivé."
    )
    gemini_client = None
else:
    gemini_client = {"api_key": gemini_key.strip()}


class QueryRequest(BaseModel):
    question: str
    top_k: int = 3
    ticker: str | None = None
    quant_data: dict | None = None  # Recevra {price, rsi, algo_signal, ...}


@app.post("/api/rag/query")
def process_query(request: QueryRequest):
    try:
        payload = rag_engine.build_rag_payload(
            query=request.question,
            top_k=request.top_k,
            ticker=request.ticker,
            quant_data=request.quant_data,
        )

        if gemini_client is None:
            payload["answer"] = (
                "Contexte extrait avec succès. La clé GEMINI_API_KEY est absente "
                "ou vide."
            )
            payload["llm_status"] = "disabled (missing GEMINI_API_KEY)"
            payload["llm_error"] = "Clé API Gemini absente ou vide."
            return payload

        try:
            headers = {
                "Authorization": f"Bearer {gemini_client['api_key']}",
                "Content-Type": "application/json",
            }
            
            prompt_content = payload.get("prompt") or request.question

            # Endpoint OpenAI-compatible de Google pour Gemini 2.0 Flash
            response = requests.post(
                "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
                headers=headers,
                json={
                    "model": "gemini-3.6-flash",
                    "messages": [{"role": "user", "content": prompt_content}],
                    "temperature": 0.2,
                },
                timeout=30,
            )
            
            if response.status_code != 200:
                logging.error(f"Gemini API Error Response ({response.status_code}): {response.text}")

            response.raise_for_status()
            response_json = response.json()
            payload["answer"] = response_json["choices"][0]["message"]["content"]
            payload["llm_status"] = "success (gemini-2.0-flash)"
            
        except requests.exceptions.HTTPError as llm_err:
            logging.exception("Gemini HTTP error while generating the answer.")
            payload["answer"] = (
                "Contexte extrait avec succès, mais l'appel LLM (Gemini) a échoué."
            )
            try:
                error_detail = response.json()
            except Exception:
                error_detail = {"error": str(llm_err)}
            msg = str(error_detail.get("error", {}).get("message", llm_err))
            payload["llm_error"] = f"Erreur API Gemini: {msg}"
            payload["llm_error_detail"] = str(msg)
            
        except requests.exceptions.RequestException as llm_err:
            logging.exception("Gemini network connection error.")
            payload["answer"] = (
                "Contexte extrait avec succès, mais l'appel LLM (Gemini) a échoué."
            )
            payload["llm_error"] = "Problème de connexion réseau vers l'API Gemini."
            payload["llm_error_detail"] = str(llm_err)

        return payload

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Erreur interne RAG: {str(e)}"
        )


@app.get("/")
def read_root():
    return {"status": "ok"}


@app.post("/api/rag/upload")
async def upload_document(
    file: UploadFile = File(...), ticker: str = Form(...)
):
    try:
        contents = await file.read()
        nb_chunks = rag_engine.add_document_from_file(
            file_bytes=contents, filename=file.filename, ticker=ticker
        )
        return {
            "status": "success",
            "filename": file.filename,
            "ticker": ticker.upper(),
            "chunks_added": nb_chunks,
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur lors de l'indexation du fichier: {str(e)}",
        )
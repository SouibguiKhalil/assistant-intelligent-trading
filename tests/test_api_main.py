import types

import openai

from src.api import main


class FakeCompletions:
    def create(self, **kwargs):
        raise openai.AuthenticationError(
            "Invalid API key",
            response=None,
            body={"error": {"message": "Invalid API key"}},
        )


class FakeClient:
    chat = types.SimpleNamespace(completions=FakeCompletions())


def test_process_query_returns_specific_openai_auth_error(monkeypatch):
    monkeypatch.setattr(main, "openai_client", FakeClient())
    monkeypatch.setattr(
        main.rag_engine,
        "build_rag_payload",
        lambda **kwargs: {
            "prompt": "test prompt",
            "context": ["context"],
        },
    )

    response = main.process_query(main.QueryRequest(question="test question"))

    assert response["answer"] == (
        "Contexte extrait avec succès, mais l'appel LLM (OpenAI) a échoué."
    )
    assert response["llm_error"] == "Clé API OpenAI invalide ou non autorisée."

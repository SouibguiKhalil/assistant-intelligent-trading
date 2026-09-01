from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st

# 1. Configuration de la page
st.set_page_config(
    page_title="Trading Intelligence Platform",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Style CSS personnalisé
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0e1117;
    }
    .metric-card {
        background-color: #1e222d;
        border-radius: 8px;
        padding: 15px;
        border: 1px solid #2a2e39;
    }
    </style>
""",
    unsafe_allow_html=True,
)


import os
import sqlite3

# 2. Fonctions utilitaires & données de démo financières
def get_latest_recommendation(ticker: str):
    """Récupère la dernière recommandation calculée depuis la base SQLite."""
    db_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "trading.db"))
    if not os.path.exists(db_path):
        return "HOLD", "Base de données non disponible."
    
    try:
        conn = sqlite3.connect(db_path)
        # Charger dans un DataFrame pandas pour gérer dynamiquement les colonnes date/timestamp
        df = pd.read_sql(f"SELECT * FROM recommendations WHERE ticker = '{ticker.upper()}'", conn)
        conn.close()
        
        if df.empty:
            return "HOLD", f"Aucune recommandation trouvée dans la BDD pour {ticker}."
            
        date_col = "date" if "date" in df.columns else ("timestamp" if "timestamp" in df.columns else None)
        if date_col:
            df[date_col] = pd.to_datetime(df[date_col])
            df = df.sort_values(by=date_col)
            
        last_row = df.iloc[-1]
        rec = last_row.get("recommendation", "HOLD")
        exp = last_row.get("explanation", "Aucune explication générée.")
        return rec, exp
    except Exception as e:
        return "HOLD", f"Erreur de lecture BDD : {str(e)}"

def generate_mock_stock_data(ticker: str):
    """Génère des données de cours synthétiques avec indicateur RSI pour l'affichage."""
    dates = [datetime.now() - timedelta(days=i) for i in range(90, 0, -1)]
    np.random.seed(sum(ord(c) for c in ticker))

    base_price = 180.0 if ticker == "AAPL" else 220.0
    returns = np.random.normal(0.001, 0.02, 90)
    prices = base_price * np.exp(np.cumsum(returns))

    df = pd.DataFrame(
        {
            "Date": dates,
            "Open": prices * (1 - np.random.uniform(0, 0.01, 90)),
            "High": prices * (1 + np.random.uniform(0, 0.015, 90)),
            "Low": prices * (1 - np.random.uniform(0, 0.015, 90)),
            "Close": prices,
            "Volume": np.random.randint(1000000, 5000000, 90),
        }
    )

    # Calcul du RSI (14 jours)
    delta = df["Close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df["RSI"] = 100 - (100 / (1 + rs))
    return df


def load_real_stock_data(ticker: str):
    """Charge les vraies données de marché et indicateurs depuis la base SQLite."""
    db_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "trading.db"))
    if not os.path.exists(db_path):
        return generate_mock_stock_data(ticker)
        
    try:
        conn = sqlite3.connect(db_path)
        # On vérifie d'abord si la table technical_indicators existe
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='technical_indicators';")
        if not cursor.fetchone():
            conn.close()
            return generate_mock_stock_data(ticker)
            
        # Jointure pour récupérer les prix OHLC réels et le RSI
        query = f"""
            SELECT 
                t.timestamp as Date, 
                COALESCE(m.open, t.close) as Open, 
                COALESCE(m.high, t.close) as High, 
                COALESCE(m.low, t.close) as Low, 
                t.close as Close, 
                t.volume as Volume, 
                t.RSI_14 as RSI
            FROM technical_indicators t
            LEFT JOIN market_data m ON t.timestamp = m.timestamp AND t.ticker = m.ticker
            WHERE t.ticker = '{ticker.upper()}'
            ORDER BY t.timestamp ASC
        """
        df = pd.read_sql(query, conn)
        conn.close()
        
        if df.empty:
            return generate_mock_stock_data(ticker)
            
        # Conversion date
        df['Date'] = pd.to_datetime(df['Date'])
        # 90 derniers jours pour le graphique
        return df.tail(90).reset_index(drop=True)
    except Exception as e:
        return generate_mock_stock_data(ticker)


def plot_financial_chart(df: pd.DataFrame, ticker: str):
    """Génère un graphique boursier interactif Candlestick + RSI via Plotly."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.7, 0.3],
    )

    # Candlestick
    fig.add_trace(
        go.Candlestick(
            x=df["Date"],
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name=ticker,
        ),
        row=1,
        col=1,
    )

    # RSI
    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["RSI"],
            name="RSI (14)",
            line=dict(color="#2962FF", width=1.5),
        ),
        row=2,
        col=1,
    )

    # Lignes Surachat / Survente RSI
    fig.add_hline(
        y=70,
        line_dash="dot",
        line_color="red",
        row=2,
        col=1,
        annotation_text="Overbought (70)",
    )
    fig.add_hline(
        y=30,
        line_dash="dot",
        line_color="green",
        row=2,
        col=1,
        annotation_text="Oversold (30)",
    )

    fig.update_layout(
        template="plotly_dark",
        height=550,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis_rangeslider_visible=False,
        showlegend=False,
    )
    return fig


# 3. Barre latérale (Sidebar)
with st.sidebar:
    st.header("⚙️ Configuration")

    api_url = st.text_input(
        "URL API FastAPI", value="http://127.0.0.1:8000/api/rag/query"
    )
    selected_ticker = st.selectbox(
        "Actif à analyser", ["AAPL", "TSLA", "NVDA", "MSFT", "GOOGL"]
    )
    top_k_val = st.slider(
        "Nombre de contextes RAG (top_k)",
        min_value=1,
        max_value=10,
        value=3,
    )

    st.divider()

    # --- NOUVEAU : MODULE UPLOAD DE DOCUMENTS ---
    st.subheader("📄 Indexation RAG")
    uploaded_file = st.file_uploader(
        "Importer un rapport/news (PDF, TXT, CSV)", type=["pdf", "txt", "csv"]
    )

    if uploaded_file is not None:
        if st.button("📥 Indexer le document"):
            with st.spinner("Extraction et vectorisation dans ChromaDB..."):
                try:
                    files = {
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            uploaded_file.type,
                        )
                    }
                    data = {"ticker": selected_ticker}

                    upload_res = requests.post(
                        "http://127.0.0.1:8000/api/rag/upload",
                        files=files,
                        data=data,
                        timeout=60,
                    )

                    if upload_res.status_code == 200:
                        res_json = upload_res.json()
                        st.success(
                            f"✅ '{res_json['filename']}' indexé avec succès !"
                        )
                        st.caption(
                            f"📌 {res_json['chunks_added']} fragments ajoutés"
                            f" pour **{res_json['ticker']}**"
                        )
                    else:
                        st.error(f"Erreur backend : {upload_res.text}")
                except Exception as e:
                    st.error(f"Impossible d'envoyer le fichier : {e}")

    st.divider()

    # Test de santé de l'API
    try:
        health_resp = requests.get("http://127.0.0.1:8000/", timeout=2)
        if health_resp.status_code == 200:
            st.success("API Backend : En ligne 🟢")
        else:
            st.warning("API Backend : Réponse inattendue 🟡")
    except Exception:
        st.error("API Backend : Hors ligne 🔴")

    if st.button("Effacer l'historique du chat"):
        st.session_state.messages = []
        st.rerun()

# 4. Gestion dynamique du Ticker sélectionné
if "current_ticker" not in st.session_state:
    st.session_state.current_ticker = selected_ticker

if st.session_state.current_ticker != selected_ticker:
    st.session_state.current_ticker = selected_ticker
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Bonjour ! Je suis votre assistant trading. Posez-moi vos"
                f" questions sur **{selected_ticker}** ou les marchés"
                " financiers."
            ),
        }
    ]

# 5. En-tête principal
st.title("📈 Trading Intelligence & Assistant RAG")
st.caption("Plateforme d'analyse financière augmentée par recherche vectorielle")

# 6. Structure en 2 colonnes
col_chart, col_chat = st.columns([1.1, 0.9], gap="medium")

# --- COLONNE GAUCHE : VISUALISATION ET KPIS ---
with col_chart:
    st.subheader(f"📊 Dashboard Marché : {selected_ticker}")

    df_stock = load_real_stock_data(selected_ticker)
    last_price = df_stock["Close"].iloc[-1]
    prev_price = df_stock["Close"].iloc[-2]
    price_change = ((last_price - prev_price) / prev_price) * 100
    last_rsi = df_stock["RSI"].iloc[-1]

    rsi_status = (
        "Neutre"
        if 30 <= last_rsi <= 70
        else ("Surachat" if last_rsi > 70 else "Survente")
    )
    # Résolution dynamique du signal de trading
    rec, explanation = get_latest_recommendation(selected_ticker)
    
    # Mappage pour l'affichage visuel
    signal_display = {
        "BUY": "🟢 ACHAT (BUY)",
        "SELL": "🔴 VENTE (SELL)",
        "HOLD": "⚪ HOLD (Conservation)"
    }
    algo_signal = signal_display.get(rec, "⚪ HOLD (Conservation)")

    # Métriques clés
    m1, m2, m3 = st.columns(3)
    m1.metric("Prix Actuel", f"${last_price:.2f}", f"{price_change:+.2f}%")
    m2.metric("RSI (14)", f"{last_rsi:.1f}", rsi_status)
    m3.metric("Signal Algo", algo_signal, delta_color="off")

    # Explication du signal
    st.info(f"**Décision IA :** {explanation}")

    # Graphique interactif
    chart_fig = plot_financial_chart(df_stock, selected_ticker)
    st.plotly_chart(chart_fig, use_container_width=True)


# --- COLONNE DROITE : ASSISTANT AI RAG ---
with col_chat:
    st.subheader("🤖 Assistant RAG Trading")

    if "messages" not in st.session_state or not st.session_state.messages:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Bonjour ! Je suis votre assistant trading. Posez-moi vos"
                    f" questions sur **{selected_ticker}** ou les marchés"
                    " financiers."
                ),
            }
        ]

    # Zone d'affichage des messages
    chat_container = st.container(height=430)
    with chat_container:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if "sources" in msg and msg["sources"]:
                    with st.expander("🔍 Sources RAG consultées"):
                        for i, doc in enumerate(msg["sources"], 1):
                            meta = doc.get("metadata", {})
                            st.write(
                                f"**Document {i}** | Source:"
                                f" `{meta.get('source', 'N/A')}` | Ticker:"
                                f" `{meta.get('ticker', 'N/A')}`"
                            )
                            st.caption(doc.get("content", ""))
                            if i < len(msg["sources"]):
                                st.divider()

    # Zone de saisie utilisateur
    if user_prompt := st.chat_input(
        f"Ex: Analyse 360° pour {selected_ticker} ?"
    ):
        st.session_state.messages.append(
            {"role": "user", "content": user_prompt}
        )

        with chat_container:
            with st.chat_message("user"):
                st.markdown(user_prompt)

            with st.chat_message("assistant"):
                with st.spinner("Analyse Hybride Quant + RAG en cours..."):
                    try:
                        # Préparation des données Quant du Dashboard
                        quant_data = {
                            "price": f"{last_price:.2f}",
                            "change": f"{price_change:+.2f}%",
                            "rsi": f"{last_rsi:.1f}",
                            "rsi_status": rsi_status,
                            "algo_signal": algo_signal,
                        }

                        # Envoi vers l'API Backend avec Payload complet
                        res = requests.post(
                            api_url,
                            json={
                                "question": user_prompt,
                                "top_k": top_k_val,
                                "ticker": selected_ticker,
                                "quant_data": quant_data,
                            },
                            timeout=60,
                        )

                        if res.status_code == 200:
                            data = res.json()
                            bot_answer = data.get(
                                "answer", "Aucune réponse générée."
                            )
                            sources = data.get("sources", [])
                            llm_error = data.get("llm_error")

                            st.markdown(bot_answer)
                            if llm_error:
                                st.error(f"⚠️ Détail de l'erreur API Groq : `{llm_error}`")

                            if sources:
                                with st.expander("🔍 Sources RAG consultées"):
                                    for i, doc in enumerate(sources, 1):
                                        meta = doc.get("metadata", {})
                                        st.write(
                                            f"**Document {i}** | Source:"
                                            f" `{meta.get('source', 'N/A')}` |"
                                            " Ticker:"
                                            f" `{meta.get('ticker', 'N/A')}`"
                                        )
                                        st.caption(doc.get("content", ""))
                                        if i < len(sources):
                                            st.divider()

                            st.session_state.messages.append(
                                {
                                    "role": "assistant",
                                    "content": bot_answer,
                                    "sources": sources,
                                }
                            )
                        else:
                            err_msg = (
                                f"Erreur API ({res.status_code}) : {res.text}"
                            )
                            st.error(err_msg)
                            st.session_state.messages.append(
                                {"role": "assistant", "content": err_msg}
                            )

                    except Exception as e:
                        err_msg = (
                            "Impossible de contacter le serveur FastAPI:"
                            f" {e}"
                        )
                        st.error(err_msg)
                        st.session_state.messages.append(
                            {"role": "assistant", "content": err_msg}
                        )
        st.rerun()
import sqlite3
import pandas as pd
import streamlit as st
import plotly.express as px
import os

# Configuration de la page Streamlit
st.set_page_config(
    page_title="Visualiseur BDD Trading",
    page_icon="📊",
    layout="wide"
)

# Chemin vers la base de données SQLite
DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "trading.db")

# Si le fichier s'appelle trading.tn, ajustez le chemin :
if not os.path.exists(DB_PATH):
    DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "trading.tn")

st.title("📊 Inspection & Visualisation de la Base de Données")

if not os.path.exists(DB_PATH):
    st.error(f"❌ La base de données est introuvable à l'emplacement : `{DB_PATH}`")
    st.stop()

st.sidebar.success(f"Connecté à : {os.path.basename(DB_PATH)}")

# --- Fonction de connexion à SQLite ---
def get_connection():
    return sqlite3.connect(DB_PATH)

# --- 1. Liste des tables ---
def get_tables():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [row[0] for row in cursor.fetchall()]
    conn.close()
    return tables

tables = get_tables()

if not tables:
    st.warning("⚠️ Aucune table trouvée dans la base de données.")
    st.stop()

# Sélection de la table à examiner
selected_table = st.sidebar.selectbox("📂 Choisir une table à inspecter :", tables)

# --- 2. Chargement et affichage des données ---
conn = get_connection()
df = pd.read_sql_query(f"SELECT * FROM {selected_table}", conn)
conn.close()

st.subheader(f"📋 Table : `{selected_table}` ({len(df)} lignes)")

# Filtrage dynamique si la colonne 'ticker' est présente
if 'ticker' in df.columns:
    tickers = df['ticker'].unique().tolist()
    selected_ticker = st.sidebar.multiselect("🔍 Filtrer par Ticker (Actif) :", tickers, default=tickers)
    df = df[df['ticker'].isin(selected_ticker)]

# Affichage du tableau de données
st.dataframe(df, use_container_width=True)

# --- 3. Visualisations automatiques ---
st.markdown("---")
st.subheader("📈 Visualisation Graphique")

# Graphique pour les prix de marché (market_data / market_data_cleaned)
if {'timestamp', 'close', 'ticker'}.issubset(df.columns):
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    st.markdown("##### Évolution des Prix de Clôture (Close Price)")
    fig_price = px.line(
        df, 
        x='timestamp', 
        y='close', 
        color='ticker',
        title="Courbe des prix de clôture par actif",
        labels={'timestamp': 'Date', 'close': 'Prix ($)', 'ticker': 'Actif'}
    )
    st.plotly_chart(fig_price, use_container_width=True)

    if 'volume' in df.columns:
        st.markdown("##### Évolution des Volumes de Transaction")
        fig_vol = px.bar(
            df, 
            x='timestamp', 
            y='volume', 
            color='ticker',
            title="Volume des échanges",
            labels={'timestamp': 'Date', 'volume': 'Volume', 'ticker': 'Actif'}
        )
        st.plotly_chart(fig_vol, use_container_width=True)

# Visualisation des actualités
elif {'headline', 'timestamp'}.issubset(df.columns):
    st.markdown("##### Distribution des Actualités dans le Temps")
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['date'] = df['timestamp'].dt.date
    news_count = df.groupby('date').size().reset_index(name='nombre_news')
    
    fig_news = px.bar(
        news_count, 
        x='date', 
        y='nombre_news',
        title="Nombre d'articles par jour",
        labels={'date': 'Date', 'nombre_news': 'Nombre d\'actualités'}
    )
    st.plotly_chart(fig_news, use_container_width=True)

else:
    st.info("💡 Sélectionnez une table de marché (`market_data`, `market_data_cleaned`) ou d'actualités pour afficher des graphiques.")
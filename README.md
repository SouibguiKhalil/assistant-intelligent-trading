# 📈 Assistant Intelligent de Trading (Trading Intelligence Platform)

[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-FastAPI%20%7C%20Streamlit-ff4b4b.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![NLP & AI](https://img.shields.io/badge/AI%20%2F%20NLP-FinBERT%20%7C%20Gemini%20Pro-4285F4.svg?logo=google&logoColor=white)](https://huggingface.co/ProsusAI/finbert)
[![Vector DB](https://img.shields.io/badge/Vector%20Store-ChromaDB-purple.svg)](https://www.trychroma.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Système décisionnel hybride d'analyse financière** combinant **l'Analyse Technique Quantitative**, le **NLP Financier (FinBERT)**, la **Recherche Vectorielle sémantique (RAG - ChromaDB)** et les **LLMs (Google Gemini)** pour générer des recommandations de trading actionnables et explicables.

---

## 📑 Table des Matières

- [🌟 Aperçu du Projet](#-aperçu-du-projet)
- [🏛️ Architecture du Système](#️-architecture-du-système)
- [✨ Fonctionnalités Clés](#-fonctionnalités-clés)
- [🛠️ Stack Technologique](#️-stack-technologique)
- [📂 Structure du Projet](#-structure-du-projet)
- [🚀 Guide de Démarrage Rapide](#-guide-de-démarrage-rapide)
  - [Prérequis](#prérequis)
  - [Installation](#installation)
  - [Configuration (.env)](#configuration-env)
  - [Initialisation de la Base de Données & Données](#initialisation-de-la-base-de-données--données)
  - [Lancement de l'Application](#lancement-de-lapplication)
- [📊 Pipeline & Modules](#-pipeline--modules)
  - [1. Ingestion & Collecte Multi-sources](#1-ingestion--collecte-multi-sources)
  - [2. Traitement NLP & Analyse Technique](#2-traitement-nlp--analyse-technique)
  - [3. Moteur RAG & Explicabilité](#3-moteur-rag--explicabilité)
  - [4. Moteur de Décision & Backtesting](#4-moteur-de-décision--backtesting)
- [🔌 API Endpoints](#-api-endpoints)
- [🖥️ Interface Utilisateur (Dashboard)](#️-interface-utilisateur-dashboard)
- [📈 Métriques de Performance & Backtest](#-métriques-de-performance--backtest)
- [👤 Auteur & Remerciements](#-auteur--remerciements)

---

## 🌟 Aperçu du Projet

Dans les marchés financiers volatils, la prise de décision optimale exige à la fois une **rigueur statistique quantitative** et une **compréhension qualitative immédiate de l'actualité financière**.

Ce projet propose une **plateforme unifiée de bout en bout** capable de :
1. Ingérer les cours boursiers en temps réel et les flux d'actualités financières.
2. Calculer des indicateurs techniques avancés (RSI, MACD, Bollinger Bands, ATR, etc.).
3. Quantifier le sentiment des marchés via **FinBERT** (modèle BERT spécialisé en finance).
4. Indexer sémantiquement les nouvelles financières dans une base vectorielle **ChromaDB**.
5. Fournir des recommandations d'achat/vente/maintien avec **explications textuelles auditables** grâce à un pipeline **RAG** propulsé par **Google Gemini**.
6. Simuler et backtester la stratégie sur des données historiques avec calcul du **Ratio de Sharpe**, du **Drawdown Max** et du **Win Rate**.

---

## 🏛️ Architecture du Système

```mermaid
flowchart TD
    subgraph Ingestion ["1. Ingestion & Sources"]
        A1[Yahoo Finance / yfinance] -->|Données Marché OHLCV| B1[(Base SQLite / CSV)]
        A2[News APIs / Flux RSS] -->|Articles & Actualités| B2[(Articles & Textes)]
    end

    subgraph Processing ["2. Traitement & Feature Engineering"]
        B1 --> C1[Calcul Indicateurs Techniques\nRSI, MACD, SMA, Bollinger]
        B2 --> C2[Inférence FinBERT\nSentiment Positif / Neutre / Négatif]
        C1 & C2 --> D1[Matrice de Features Enrichies]
        B2 --> D2[Génération d'Embeddings\nVector Store ChromaDB]
    end

    subgraph Engine ["3. Moteurs Décisionnels & RAG"]
        D1 --> E1[Moteur de Recommandation\nScoring Hybride BUY / HOLD / SELL]
        D2 & D1 --> E2[Moteur RAG & Gemini LLM\nGénération d'Explications Financières]
        E1 --> E3[Moteur de Backtesting\nSharpe, PnL, Drawdown]
    end

    subgraph Delivery ["4. Interfaces & Restitution"]
        E1 & E2 & E3 --> F1[API REST FastAPI\n/api/rag/query, /backtest]
        F1 --> G1[Dashboard Streamlit\nGraphiques Plotly & Copilote IA]
    end
```

---

## ✨ Fonctionnalités Clés

- **Multi-actifs & Multi-indicateurs** : Prise en charge des tickers majeurs (AAPL, MSFT, GOOGL, NVDA, TSLA, BTC-USD, etc.).
- **Analyse de Sentiment FinBERT** : Score de confiance et polarité (Bullish / Bearish / Neutral) appliqués aux titres et dépêches financières.
- **Moteur RAG Hybride** : Récupération des articles les plus pertinents corrélés au contexte quantitatif pour alimenter les prompts du LLM.
- **Explicabilité Transparente** : Justification causale de chaque signal émis (combinaison des signaux techniques et de l'analyse fondamentale).
- **Simulateur de Backtesting** : Évaluation quantitative des performances stratégiques comparées au *Buy & Hold*.
- **Dashboard Interactif Haute Performance** : Chandeliers japonais dynamiques, graphiques de distribution de sentiment, console d'audit et terminal RAG interactif.

---

## 🛠️ Stack Technologique

| Domaine | Technologies / Bibliothèques |
| :--- | :--- |
| **Langage & Core** | Python 3.10+, SQLite, NumPy, Pandas |
| **Analyse Technique** | `yfinance`, `ta`, `pandas-ta`, `scipy` |
| **NLP & Deep Learning** | `transformers` (Hugging Face), `torch`, `FinBERT` |
| **Vector DB & RAG** | `chromadb`, `sentence-transformers`, `Google Gemini API` |
| **API & Backend** | `FastAPI`, `Uvicorn`, `Pydantic` |
| **Frontend & Data Viz** | `Streamlit`, `Plotly`, `Matplotlib`, `Seaborn` |
| **Qualité & Tests** | `pytest`, `flake8`, `black` |

---

## 📂 Structure du Projet

```text
assistant-intelligent-trading/
├── data/                         # Données brutes, enrichies et base SQLite
│   ├── enriched_features.csv     # Matrice de données techniques + sentiment
│   ├── trading.db                # Base de données relationnelle SQLite
│   └── trading_backup.db
├── reports/                      # Rapports d'analyse et figures générées
│   └── figures/                  # Graphiques d'EDA, corrélations, distributions
├── src/                          # Code source principal
│   ├── api/                      # Backend FastAPI
│   │   └── main.py               # Routes d'inférence, RAG et santé
│   ├── ingestion/                # Pipelines de collecte de données
│   │   ├── collect_market.py     # Ingestion des données de marché
│   │   ├── collect_news.py       # Collecte des actualités financières
│   │   └── init_market_data.py   # Script d'amorce des données
│   ├── processing/               # Traitement du signal et NLP
│   │   ├── technical_indicators.py # Calcul de RSI, MACD, Bollinger, etc.
│   │   ├── sentiment.py          # Modèle FinBERT pour scoring de sentiment
│   │   ├── aggregate_sentiment.py# Agrégation temporelle du sentiment
│   │   └── build_features.py     # Fusion des indicateurs et sentiments
│   ├── rag/                      # Moteur de recherche sémantique & IA générative
│   │   ├── index_store.py        # Gestion de la base vectorielle ChromaDB
│   │   └── rag_engine.py         # Orchestrateur RAG & intégration Gemini
│   ├── trading/                  # Stratégies d'investissement
│   │   └── strategy.py           # Logique de règles & génération de signaux
│   ├── ui/                       # Dashboard interactif
│   │   └── app.py                # Interface Streamlit multi-onglets
│   ├── visualization/            # Scripts d'analyse exploratoire (EDA)
│   │   ├── eda_report.py         # Générateur de rapports statistiques
│   │   └── visualize_phase2.py   # Visualisations des features
│   ├── backtest.py               # Moteur de simulation historique
│   ├── db.py                     # Connecteur SQLite & requêtes ORM-like
│   ├── explainability.py         # Interprétabilité des signaux
│   └── recommendation.py         # Moteur de synthèse décisionnelle
├── tests/                        # Tests unitaires et d'intégration
│   └── test_api_main.py          # Tests des endpoints FastAPI
├── refresh_db.py                 # Script de rafraîchissement global
├── requirements.txt              # Dépendances du projet
└── README.md                     # Documentation officielle du projet
```

---

## 🚀 Guide de Démarrage Rapide

### Prérequis

- **Python 3.10 ou supérieur** installé.
- Un gestionnaire d'environnement virtuel (`venv` ou `conda`).
- *(Optionnel mais recommandé)* Une clé API **Google Gemini** pour l'explication générative RAG.

---

### Installation

1. **Cloner le dépôt :**
   ```bash
   git clone https://github.com/votre-compte/assistant-intelligent-trading.git
   cd assistant-intelligent-trading
   ```

2. **Créer et activer un environnement virtuel :**
   ```bash
   # Sous Windows (PowerShell)
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1

   # Sous Linux / MacOS
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Installer les dépendances :**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

### Configuration (.env)

Créez un fichier `.env` à la racine du projet en vous basant sur les variables ci-dessous :

```env
# Clé API Google Gemini (pour le moteur RAG)
GEMINI_API_KEY=votre_cle_gemini_api_ici

# Paramètres de la base de données (optionnels)
DB_PATH=data/trading.db

# Paramètres API
API_HOST=0.0.0.0
API_PORT=8000
```

---

### Initialisation de la Base de Données & Données

Exécutez le pipeline d'ingestion et d'enrichissement :

```bash
# 1. Collecter et initialiser les données de marché et de sentiment
python -m src.ingestion.init_market_data

# 2. Construire la matrice de features enrichies
python -m src.processing.build_features

# 3. Mettre à jour la base de données et les recommandations
python refresh_db.py
```

---

### Lancement de l'Application

Vous pouvez lancer l'API backend et le dashboard frontend en parallèle :

#### 1. Démarrer le Serveur FastAPI (Backend)
```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
```
> L'API et sa documentation Swagger interactive seront accessibles à : `http://127.0.0.1:8000/docs`

#### 2. Démarrer l'Interface Streamlit (Frontend)
```bash
streamlit run src.ui.app.py
```
> Le Dashboard sera disponible dans votre navigateur sur : `http://localhost:8501`

---

## 📊 Pipeline & Modules

### 1. Ingestion & Collecte Multi-sources
- `collect_market.py` : Extraction automatique des prix quotidiens (Open, High, Low, Close, Volume).
- `collect_news.py` : Scrapping et agrégation de flux RSS et actualités financières.

### 2. Traitement NLP & Analyse Technique
- `technical_indicators.py` : Calcul des moyennes mobiles (SMA 20/50/200), RSI (14), MACD (12, 26, 9), bandes de Bollinger, ATR.
- `sentiment.py` : Tokenisation et inférence avec `ProsusAI/finbert` produisant une distribution de probabilité sur 3 classes : `Positive`, `Negative`, `Neutral`.
- `aggregate_sentiment.py` : Lissage temporel et calcul de score composite de sentiment journalier.

### 3. Moteur RAG & Explicabilité
- `index_store.py` : Découpage des textes en chunks, vectorisation et indexation sous **ChromaDB**.
- `rag_engine.py` : Requête sémantique hybride (top-k articles similaires + indicateurs chiffrés actuels) injectée dans le prompt LLM de Gemini pour formuler une analyse professionnelle argumentée.

### 4. Moteur de Décision & Backtesting
- `recommendation.py` : Combinaison pondérée du score technique ($W_{tech}$) et du score de sentiment ($W_{sent}$) pour classifier l'actif (`STRONG BUY`, `BUY`, `HOLD`, `SELL`, `STRONG SELL`).
- `backtest.py` : Simulation d'exécution d'ordres, calcul du capital final, du retour sur investissement cumulé et de la courbe de *Drawdown*.

---

## 🔌 API Endpoints

| Méthode | Route | Description |
| :--- | :--- | :--- |
| `GET` | `/` ou `/docs` | Documentation Swagger / OpenAPI |
| `POST` | `/api/rag/query` | Analyse RAG combinant question, ticker et contexte quantitatif |
| `GET` | `/api/recommendations/{ticker}` | Récupère le dernier signal et son explication |
| `POST` | `/api/backtest` | Lance une simulation de backtest personnalisée |

#### Exemple de requête RAG :
```json
POST /api/rag/query
{
  "question": "Faut-il acheter AAPL compte tenu des dernières annonces ?",
  "top_k": 3,
  "ticker": "AAPL",
  "quant_data": {
    "price": 224.50,
    "rsi": 42.1,
    "macd_signal": "BULLISH_CROSSOVER"
  }
}
```

---

## 🖥️ Interface Utilisateur (Dashboard)

L'application Streamlit propose une navigation intuitive organisée en modules :
- **📈 Vue Marché & Analyse Technique** : Graphique en chandeliers interactif avec superpositions (Bollinger, SMA) et sous-fenêtres (RSI, MACD, Volume).
- **🧠 Analyse de Sentiment FinBERT** : Jauge de sentiment en temps réel et liste des dernières dépêches analysées avec niveau de confiance.
- **🤖 Copilote Financier RAG** : Chatbot intelligent répondant en langage naturel sur l'état d'un actif en citant ses sources.
- **🧪 Backtesting & Stratégie** : Paramétrage du capital initial, stop-loss, take-profit et visualisation du PnL.

---

## 📈 Métriques de Performance & Backtest

Le système évalue automatiquement la performance des stratégies selon les standards quantitatifs :
- **Rendement Cumulé (Cumulative Return)** : Comparé au benchmark (Buy & Hold).
- **Ratio de Sharpe Annualisé** : Mesure de la rentabilité ajustée du risque.
- **Drawdown Maximum (Max DD)** : Perte maximale enregistrée depuis un pic de performance.
- **Taux de Réussite (Win Rate)** : Pourcentage de transactions clôturées en gain.

---

## 👤 Auteur & Remerciements

- **Projet réalisé dans le cadre d'un stage en Data Science & Intelligence Artificielle.**
- Spécialité : *Traitement Automatique du Langage Naturel (NLP) & Finance Quantitative*.

---

<div align="center">
  <sub>Développé avec rigueur et passion pour l'IA appliquée aux marchés financiers.</sub>
</div>

<div align="center">

# FinSight AI — Personal Finance & NLP-to-SQL Intelligence

![FinSight AI](https://img.shields.io/badge/FINSIGHT_AI-PERSONAL_FINANCE_INTELLIGENCE-0EA5E9?style=for-the-badge&labelColor=1E293B)

**A production-grade full-stack AI personal finance platform for automated expense categorization, statistical anomaly detection, 30-day spend forecasting, and zero-cost NLP-to-SQL analytics.**

![React](https://img.shields.io/badge/React-19-20232A?style=flat-square&logo=react&logoColor=61DAFB)
![TypeScript](https://img.shields.io/badge/TypeScript-5.x-3178C6?style=flat-square&logo=typescript&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat-square&logo=fastapi&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML_Pipeline-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-Ledger-003B57?style=flat-square&logo=sqlite&logoColor=white)

[Live App](https://finsightai-app.vercel.app/) • [Live API](https://finsight-expense-analyzer.vercel.app/) • [Architecture](#%EF%B8%8F-architecture) • [ML Engines](#-multi-model-ml--nlp-system) • [NLP-to-SQL](#-local-nlp-to-sql-copilot-engine)

</div>

---

## 🎯 Overview

**FinSight AI** is a full-stack **machine learning and financial analytics system** that transforms raw Indian bank and UPI CSV statements into real-time spending intelligence. Unlike static expense trackers, FinSight combines supervised NLP classification, human-in-the-loop active learning, unsupervised outlier detection, and a deterministic **NLP-to-SQL Copilot** that answers plain-English financial questions without relying on external paid LLM APIs.

### Key Capabilities

* **Multi-Model ML Pipeline:** 5 specialized analytical engines working in concert across categorization, outlier detection, subscription discovery, forecasting, and natural-language querying.
* **Human-in-the-Loop Active Learning:** Retrains the Naive Bayes classifier on the fly whenever a user corrects a transaction category in the UI.
* **Zero-Cost Local NLP-to-SQL:** Converts English questions into auditable SQLite `SELECT` queries using TF-IDF cosine similarity with sub-50ms latency.
* **Serverless Cold-Start Resilience:** Automatically initializes and seeds 6 months of realistic Indian transaction data (`₹` INR) on ephemeral serverless deployments.

---

## 🏗️ Architecture

FinSight AI uses a decoupled **Client–Server ML Architecture** where the React/TypeScript frontend communicates over REST with a serverless FastAPI inference engine backed by SQLite.

```mermaid
flowchart TD
    User["User / React Frontend\n(finsightai-app.vercel.app)"] -->|"HTTPS / JSON / CSV FormData"| API["FastAPI Serverless Server\n(finsight-expense-analyzer.vercel.app)"]
    API --> Ingest

    subgraph CoreEngine["FinSight Core Engine"]
        direction TB
        Ingest["CSV & Indian Bank\nNormalizer"]

        subgraph EnginePool["ML & NLP Engine Pool"]
            direction LR
            Cat["TF-IDF + Naive Bayes\nClassifier"]
            Anom["Z-Score Outlier\nDetector"]
            Sub["Recurring Cadence\nDetector"]
            Fore["30-Day Linear\nForecaster"]
        end

        Copilot["Local NLP-to-SQL\nCopilot Engine"]
    end

    Ingest --> Cat
    Ingest --> Anom
    Ingest --> Sub
    Ingest --> Fore
    EnginePool <-->|"Read / Write / Retrain"| DB[("SQLite Ledger\n& Feedback Store")]
    Copilot <-->|"Parameterized SELECT"| DB
    DB -->|"JSON KPIs, Charts & SQL"| User
```

---

## 🧠 Multi-Model ML & NLP System

The backend is composed of **5 specialized analytical engines**, each handling a distinct stage of the financial intelligence pipeline:

1. **🏷️ NLP Categorization Engine (`TF-IDF + MultinomialNB`)**
   * **Role:** The "Classifier" of the system.
   * **Responsibility:** Vectorizes noisy UPI handles and bank narrations using word and sub-word n-grams, predicting one of 8 spending categories (`Food & Dining`, `Transport`, `Groceries`, `Shopping`, `Subscriptions`, `Utilities & Bills`, `Health`, `Entertainment`) alongside calibrated `predict_proba()` confidence scores.
   * **Output:** `category` label and `confidence` score (`0.0` – `1.0`) per transaction.

2. **🔄 Active-Learning Feedback Engine (`POST /api/feedback`)**
   * **Role:** The "Optimizer" of the system.
   * **Responsibility:** Captures user category corrections from the Smart Ledger, persists ground-truth labels in SQLite, and immediately re-fits the Naive Bayes model on combined seed + user-corrected examples.
   * **Output:** Updated classifier weights and `100%` verified confidence on corrected records.

3. **🚨 Z-Score Anomaly Detector**
   * **Role:** The "Risk Guard" of the system.
   * **Responsibility:** Computes statistical mean ($\mu$) and standard deviation ($\sigma$) across transaction amounts to flag high-value spending spikes exceeding the Z-score threshold ($z = \frac{x - \mu}{\sigma}$).
   * **Output:** Boolean `is_anomaly` flag and prioritized outlier alerts on the dashboard.

4. **🔁 Recurring Subscription Detector**
   * **Role:** The "Cadence Auditor" of the system.
   * **Responsibility:** Groups normalized merchant descriptions across distinct billing cycles with low amount variance to uncover fixed monthly subscriptions.
   * **Output:** Deduplicated `subscriptions` list with estimated monthly recurring outflow (`₹/mo`).

5. **📈 30-Day Spend Forecaster**
   * **Role:** The "Projector" of the system.
   * **Responsibility:** Models historical daily spending velocity via linear trend regression to estimate upcoming 30-day cash outflow.
   * **Output:** `projected_next_30d` KPI total and daily `forecast_series` trajectory.

---

## 💬 Local NLP-to-SQL Copilot Engine

FinSight AI implements a deterministic **TF-IDF + Cosine Similarity NLP-to-SQL Engine** (`POST /api/chat`) so users can interrogate their ledger in plain English with full SQL transparency:

1. **Intent Vectorization:** Embeds incoming natural-language questions alongside curated financial query templates using `TfidfVectorizer`.
2. **Cosine Similarity Matching:** Selects the highest-scoring analytical intent (merchant spend, category breakdown, outlier spikes, monthly trends, recurring bills, or savings insights).
3. **Entity & Merchant Extraction:** Extracts specific merchant tokens (e.g., `Swiggy`, `Uber`, `Amazon`, `Netflix`) to bind safe query filters.
4. **Auditable SQL Execution:** Executes read-only SQLite `SELECT` queries and returns both a formatted natural-language answer and the exact `sql_used` string.

> **Why Local NLP-to-SQL?** External LLM APIs add latency, token costs, and privacy exposure for personal bank statements. Local TF-IDF intent routing executes in **< 50ms**, costs **$0**, and exposes the exact SQLite query behind every insight.

---

## 🔄 Workflow

Every CSV upload, demo reset, and copilot query follows a structured **5-Phase Execution Lifecycle**:

```mermaid
sequenceDiagram
    participant User as User / Frontend
    participant API as FastAPI Server
    participant ML as ML & NLP Pipeline
    participant DB as SQLite Ledger

    User->>API: Upload Bank CSV / Trigger Demo (POST /api/upload)

    rect rgb(30, 35, 45)
        Note over API,ML: PHASE 1: Ingestion & Normalization
        API->>ML: Normalize Dates, UPI Narrations & Amounts (INR)
    end

    rect rgb(30, 35, 45)
        Note over ML: PHASE 2: NLP Categorization
        ML->>ML: TF-IDF Vectorization + MultinomialNB Inference
    end

    rect rgb(30, 35, 45)
        Note over ML: PHASE 3: Anomaly, Cadence & Forecasting
        ML->>ML: Z-Score Outlier Scan + Subscription Grouping + 30d Trend
    end

    ML->>DB: Persist Categorized Transactions & Flags
    DB-->>API: Aggregated KPIs & Time-Series
    API-->>User: Render Dashboard Charts & Smart Ledger

    rect rgb(30, 35, 45)
        Note over User,DB: PHASE 4: Human-in-the-Loop Retraining
        User->>API: Correct Category Label (POST /api/feedback)
        API->>DB: Save Ground-Truth Label & Re-fit Classifier
    end

    rect rgb(30, 35, 45)
        Note over User,DB: PHASE 5: Local NLP-to-SQL Copilot
        User->>API: Ask Financial Question (POST /api/chat)
        API->>ML: Cosine Similarity Intent + Entity Extraction
        ML->>DB: Execute Parameterized SQLite Query
        DB-->>User: Natural-Language Answer + Executed SQL Inspector
    end
```

---

## 🛠️ Tech Stack

### Frontend (`finsight.ai`)
* **Framework:** React 19 + TanStack Router / Start
* **Language:** TypeScript
* **Styling:** Tailwind CSS v4 (Pitch-Black Architectural Grid Theme)
* **Animations & UX:** Framer Motion (`AnimatePresence`, custom `$` cursor, count-up KPIs)
* **Data Visualization:** Recharts (Gradient Area Charts & Category Repartition Donut)

### Backend (`Finsight-Expense-Analyzer`)
* **API Framework:** FastAPI + Pydantic
* **Language:** Python 3.11+
* **Machine Learning & NLP:** Scikit-Learn (`TfidfVectorizer`, `MultinomialNB`, `cosine_similarity`)
* **Data Processing:** Pandas, NumPy
* **Database:** SQLite (Serverless `/tmp` auto-seeded storage)
* **Hosting:** Vercel (Python Serverless Functions + Edge Frontend)

---

## 🚀 Live Demo & Quickstart

* **Live Web Application:** [https://finsightai-app.vercel.app/](https://finsightai-app.vercel.app/)
* **Live FastAPI Backend:** [https://finsight-expense-analyzer.vercel.app/](https://finsight-expense-analyzer.vercel.app/)
* **Interactive Swagger Docs:** [https://finsight-expense-analyzer.vercel.app/docs](https://finsight-expense-analyzer.vercel.app/docs)
* **Backend Repository:** [github.com/AritraaChakraborty/Finsight-Expense-Analyzer](https://github.com/AritraaChakraborty/Finsight-Expense-Analyzer)
* **Frontend Repository:** [github.com/AritraaChakraborty/Finsight-Expense-Analyzer-Frontend](https://github.com/AritraaChakraborty/Finsight-Expense-Analyzer-Frontend)

### Run Locally

```bash
# 1. Start the FastAPI Backend
git clone [https://github.com/AritraaChakraborty/Finsight-Expense-Analyzer.git](https://github.com/AritraaChakraborty/Finsight-Expense-Analyzer.git)
cd Finsight-Expense-Analyzer
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000

# 2. Start the React Frontend (in a new terminal)
git clone [https://github.com/AritraaChakraborty/finsight.ai.git](https://github.com/AritraaChakraborty/finsight.ai.git)
cd finsight.ai
npm install
npm run dev
```

---

## ⚙️ Configuration

### Frontend (`src/config/api.ts`)
```ts
export const API_BASE_URL = "[https://finsight-expense-analyzer.vercel.app](https://finsight-expense-analyzer.vercel.app)";
```

### Backend Environment Variables (`.env`)
```env
# Database & Serverless Storage
DB_PATH=/tmp/finsight.db

# ML Pipeline Defaults
ANOMALY_Z_THRESHOLD=2.2
FORECAST_HORIZON_DAYS=30
DEFAULT_CURRENCY=INR
```

---

<div align="center">

**[FinSight AI] Personal Finance Intelligence** *Automated. Explainable. Real-Time.*

Built by **Aritraa Chakraborty** • [GitHub](https://github.com/AritraaChakraborty) • [LinkedIn](https://www.linkedin.com/in/aritraachakraborty) • [X](https://x.com/aritraa14)

</div>

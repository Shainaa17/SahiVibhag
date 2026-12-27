# SahiVibhag Frontend (React + Vite)

Minimal responsive dashboard for **SahiVibhag** (Hindi & Punjabi Government of India Ministry Classification).

## Features
- **Overview:** Project summary, 8 ministry categories, Hindi (1,405) and Punjabi (316) counts, temporal splits.
- **Live Classification:** Real predictions via the local Flask API (`frontend/backend/app.py`) running the exact winning `BoW + ComplementNB(alpha=1.0)` pipeline and existing `text_utils.py` preprocessing. Zero fake predictions.
- **Model Performance:** Verified test metrics (Accuracy `94.59%`, Macro F1 `94.58%`, Weighted F1 `94.59%`, ROC-AUC `99.63%`), interactive ML vs DNN chart, and leaderboard.
- **Experiments:** Original 300-dpi figures for optimizers, activations, learning rate, batch size, regularization, confusion matrices, and ROC curves.
- **About:** Concise summary of scraping, preprocessing, TF-IDF/BoW, ML, NumPy DNN, and optimizers.

## Setup & Run

### 1. Start Flask Backend (for Live Classification)
```bash
pip install -r frontend/backend/requirements.txt
python frontend/backend/app.py
```
Runs at `http://127.0.0.1:5000` (fits `BoW + ComplementNB(alpha=1.0)` on `hindi_train.csv` at startup in ~0.3 s, since no `.pkl`/`.joblib` model file is stored in the repo).

### 2. Start React + Vite Frontend
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`. Vite proxies `/api` requests to the Flask backend automatically.

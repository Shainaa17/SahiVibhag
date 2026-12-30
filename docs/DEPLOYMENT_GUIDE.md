# SahiVibhag 2.0 — Deployment Guide

## 1. Important Architecture Distinction
- **GitHub Pages (`.github/workflows/deploy.yml`)** hosts **only static frontend assets** (`frontend/dist`). It does **not** run Python/Flask, SQLite, or live ML endpoints.
- **Full interactive features** (live classification, XAI, language detection/normalization, PDF export, feedback, and admin active learning) require a running **Flask backend**.

## 2. Local Development Setup
```bash
# 1. Backend environment (Python 3.11+)
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r frontend\backend\requirements.txt scipy matplotlib pytest reportlab

# 2. (Optional) Enable protected admin endpoints
set SAHIVIBHAG_ADMIN_TOKEN=your-local-random-token

# 3. Run Flask API on http://127.0.0.1:5000
.venv\Scripts\python.exe frontend\backend\app.py

# 4. Run React + Vite dev server on http://localhost:5173 (proxies /api -> 127.0.0.1:5000)
npm --prefix frontend install
npm --prefix frontend run dev
```

## 3. Environment Variables (Backend)
| Variable | Required | Purpose |
|---|---|---|
| `SAHIVIBHAG_ADMIN_TOKEN` | Only for `/api/admin/*` | Enables protected admin endpoints (fail closed `403` when unset). |
| `SAHIVIBHAG_DB_PATH` | Optional | Override SQLite database path (defaults to `frontend/backend/data/sahivibhag.db`). |

## 4. Production Deployment Recommendations
- Serve Flask behind **Gunicorn / Waitress** with HTTPS termination (Nginx/Caddy).
- Mount persistent disk storage for SQLite DB, versioned CSV datasets, and candidate `.pkl` artifacts.
- Install Noto Devanagari & Gurmukhi TTF fonts on Linux hosts so ReportLab PDF export embeds Indic glyphs without falling back to `Helvetica`.
- Restrict CORS origins and replace shared token auth with RBAC / OAuth2 before exposing `/api/admin/*` publicly.

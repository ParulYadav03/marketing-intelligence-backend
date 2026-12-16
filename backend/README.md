# Marketing Intelligence Backend

FastAPI service for the AI Marketing Intelligence Agent. It validates synthetic marketing data, calculates campaign metrics and trends, and calls Gemini to generate actionable recommendations grounded in those metrics.

## Requirements

- Python 3.10 or newer
- A Gemini API key for recommendation generation
- Supabase credentials are optional; they enable the existing analysis/recommendation persistence endpoints

## Local setup (Windows PowerShell)

Run these commands from this `backend` directory:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set `GEMINI_API_KEY`. `GEMINI_MODEL` is optional and defaults to `gemini-3.5-flash-lite`. Never commit `.env` or expose the key in frontend code.

To enable Supabase-backed records, also set `SUPABASE_URL` and `SUPABASE_ANON_KEY`. Without them, the API can still analyze CSV/JSON input and generate recommendations, but Supabase-backed persistence endpoints are unavailable. Apply the SQL in `supabase/schema.sql` to create the analysis and `recommendation_decisions` tables before using persistent history or review decisions. `SUPABASE_DB_URL` is only used by the optional Supabase setup script.

Start the API:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Check `http://localhost:8000/health` or open the interactive API docs at `http://localhost:8000/docs`.

The backend permits the local Vite origin `http://localhost:5173` by default. Set `FRONTEND_URL` to another full origin if needed.

## API flow

- `POST /api/analyze`: calculate KPIs, channel breakdown, daily trends, and top campaigns. This metrics calculation is deterministic and does not call Gemini.
- `POST /api/recommendations`: call Gemini with the calculated metrics and validate its response. This endpoint requires `GEMINI_API_KEY`; provider failures return an error and do not fall back to static recommendations.
- `POST /api/recommendations/icp`: generate a market-specific, evidence-grounded Ideal Customer Profile from a saved analysis payload. Returns an explicit insufficient-data result when channel performance evidence is unavailable.
- `GET /api/analyze/sample`: calculate insights for built-in synthetic data.
- `GET /api/history` and `GET /api/analysis/history`: return both `history` and `analyses` keys with complete saved analysis payloads.
- `DELETE /api/analyses/{analysis_id}`: delete a saved analysis and its recommendation decisions for the supplied `user_id`. Returns 404 when the analysis is not found and 500 on Supabase failures.
- `POST /api/recommendations/status` and `GET /api/recommendations/status`: persist and load `approved`, `rejected`, and `later` decisions by analysis and recommendation.
- `GET /health`: health check.

CSV input must contain `date,campaign,channel,spend,revenue,clicks,conversions,impressions`. Numeric metric cells must be present, finite, and non-negative; zero is allowed. Blank, non-numeric, infinite, and negative values return a validation error identifying the column and CSV row. JSON analysis requests use the same numeric validation.

## Tests

Run from this directory:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Tests use synthetic data and mocked Gemini responses; no live API key is needed for the test suite. Use a separate live smoke test with synthetic data to verify real Gemini credentials and deployment configuration.

## Environment variable reference

| Variable | Required | Purpose |
|---|---:|---|
| `GEMINI_API_KEY` | For recommendations | Server-side Gemini authentication |
| `GEMINI_MODEL` | No | Optional Gemini model override |
| `FRONTEND_URL` | No | Additional allowed CORS origin |
| `SUPABASE_URL` | No | Supabase project URL for persistence |
| `SUPABASE_ANON_KEY` | No | Supabase key for persistence |
| `SUPABASE_DB_URL` | No | Optional setup script database connection |
| `PORT` | Deployment-specific | Port setting for a hosting platform |

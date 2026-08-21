# Iris XGBoost MLOps Demo

A minimal end-to-end MLOps stack: train an XGBoost classifier on the Iris dataset,
serve predictions with FastAPI, front it with a static HTML page, put Nginx in
front as a reverse proxy, track experiments with MLflow, and run the whole
thing with Docker Compose.

## Architecture

```text
browser -> nginx (:80) -> serves frontend/index.html
                        -> proxies /predict, /health -> api (:8000, FastAPI)
train job -> loads Iris, trains XGBoost, logs run to mlflow (:5000),
             saves model to a shared volume that the api reads at startup
```

## Project layout

- `ml/train.py` — trains the XGBoost model, logs params/metrics/model to MLflow,
  and saves a `joblib` bundle for the API to load.
- `app/main.py` — FastAPI app: `/health`, `/predict`.
- `frontend/index.html` — plain HTML/JS form that calls `/predict`.
- `nginx/nginx.conf` — reverse proxy: serves the frontend and proxies API routes.
- `docker-compose.yml` — wires up `mlflow`, `train`, `api`, `nginx`.

## Run locally without Docker

```bash
uv sync   # or: pip install -r requirements.txt

# 1. Train (logs to a local sqlite:///mlruns.db store by default)
python ml/train.py

# 2. Serve the API
uvicorn app.main:app --reload --port 8000

# 3. Open frontend/index.html directly, or serve it and point fetch() at
#    http://localhost:8000/predict
```

View the MLflow dashboard for these local runs:

```bash
mlflow ui --backend-store-uri sqlite:///mlruns.db
# open http://localhost:5000
```

## Run with Docker Compose

```bash
docker compose up --build
```

This will:

1. Start an MLflow tracking server on `http://localhost:5000` (built from the
   same app image, running `mlflow server` against a sqlite backend).
2. Run the `train` job once, which trains the model and logs the run to MLflow.
3. Start the FastAPI service (`api`) once training has completed, loading the
   trained model from a shared volume.
4. Start Nginx on `http://localhost` — this is the entrypoint: it serves the
   frontend and reverse-proxies `/predict` and `/health` to the API.

Visit `http://localhost` for the UI, `http://localhost:5000` for the MLflow
dashboard (runs, params, metrics, logged model artifacts), and
`http://localhost/docs` for the FastAPI docs.

To retrain (e.g. after changing hyperparameters in `ml/train.py`):

```bash
docker compose run --rm train
docker compose restart api
```

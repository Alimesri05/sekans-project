#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

pip install -q -r requirements.txt

if [ ! -f "ml/models/sentiment_fa.joblib" ]; then
  python3 ml/train_models.py
fi

PORT="${PORT:-3000}"
exec python3 -m uvicorn app:app --host 0.0.0.0 --port "$PORT"

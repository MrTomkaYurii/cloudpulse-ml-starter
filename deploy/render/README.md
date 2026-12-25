# Deploy to Render

1. Commit the serving artifacts: `git add -f artifacts/champion.onnx artifacts/challenger.onnx`.
2. Render: **New > Blueprint**, choose this repository; Render reads `render.yaml`.
3. Enter `NEON_DATABASE_URL` in the dashboard. Without it the logs live in SQLite and disappear on every restart.
4. Check: `uv run python scripts/smoke_test_live.py --url https://<service>.onrender.com`.

Free plan: 0.1 CPU, 512 MB RAM, sleeps after 15 idle minutes ([docs](https://render.com/docs/free)).

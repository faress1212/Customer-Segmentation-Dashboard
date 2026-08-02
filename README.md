# Customer Segmentation Dashboard

Interactive Dash dashboard visualizing KMeans clustering results on mall
customer data (income, spending score, age). Built to accompany the
[Customer Segmentation](../customer-segmentation) project.

## Run locally

```bash
pip install -r requirements.txt
python app.py
```

Then open http://localhost:8050

## Deploy to Railway

1. Push this folder to a GitHub repo (or a subfolder of an existing repo).
2. On Railway: **New Project → Deploy from GitHub repo**.
3. Railway auto-detects Python + the `Procfile` and installs
   `requirements.txt` automatically. No extra config needed.
4. Once deployed, Railway gives you a public URL (e.g.
   `your-app.up.railway.app`) — that's your live dashboard link.

## Files

- `app.py` — Dash app (data loading, clustering, layout, callbacks)
- `Mall_Customers.csv` — dataset (same one used in the main project)
- `requirements.txt` — pinned dependencies
- `Procfile` — tells Railway how to start the app (`gunicorn app:server`)

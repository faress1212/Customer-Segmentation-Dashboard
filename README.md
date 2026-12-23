# Customer Segmentation Dashboard

A small Dash app I made to explore the customer segments from my [customer segmentation project](https://github.com/faress1212/customer-segmentation) interactively, instead of only looking at static plots.

The dashboard shows KMeans clusters (K=5) on mall customer data and lets you explore them by age, income, and spending score.

## Run it locally

```bash
pip install -r requirements.txt
python app.py
```

Then open http://localhost:8050

## Files

- `app.py` - the Dash app (data loading, clustering, layout, callbacks)
- `Mall_Customers.csv` - the dataset
- `requirements.txt` - dependencies
- `Procfile` - for deploying on Railway

## Why I built it

Clustering results are easier to explain when someone can click around and see the groups change. This was my practice in turning a notebook result into something a non-technical person can actually use.

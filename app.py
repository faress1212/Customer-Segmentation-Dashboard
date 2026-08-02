"""
Customer Segmentation Dashboard
Fares Shawat — Data Scientist & ML Trainee

Interactive dashboard built with Dash + Plotly, showing KMeans clustering
results on mall customer data (income, spending score, age).
"""

import os

import pandas as pd
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# ---------------------------------------------------------------------------
# Brand colors (navy + gold)
# ---------------------------------------------------------------------------
NAVY = "#0A1F44"
NAVY_LIGHT = "#12294F"
GOLD = "#F5A623"
WHITE = "#FFFFFF"
GREY = "#8B96A8"

CLUSTER_COLORS = ["#F5A623", "#4C8BF5", "#2ECC71", "#E74C3C", "#9B59B6"]

CLUSTER_LABELS = {
    0: "Standard (Mid Income, Mid Spending)",
    1: "High Value (High Income, High Spending)",
    2: "Young Spenders (Low Income, High Spending)",
    3: "Missed Opportunity (High Income, Low Spending)",
    4: "Cautious (Low Income, Low Spending)",
}

# ---------------------------------------------------------------------------
# Load data + run clustering
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(BASE_DIR, "Mall_Customers.csv"))

X = df[["Annual Income (k$)", "Spending Score (1-100)"]].values
X_scaled = StandardScaler().fit_transform(X)

kmeans = KMeans(n_clusters=5, init="k-means++", random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)
df["Segment"] = df["Cluster"].map(CLUSTER_LABELS)

sil_score = silhouette_score(X_scaled, df["Cluster"])

cluster_summary = (
    df.groupby("Cluster")
    .agg(
        Count=("Cluster", "size"),
        Avg_Income=("Annual Income (k$)", "mean"),
        Avg_Spending=("Spending Score (1-100)", "mean"),
        Avg_Age=("Age", "mean"),
    )
    .round(1)
    .reset_index()
)
cluster_summary["Segment"] = cluster_summary["Cluster"].map(CLUSTER_LABELS)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = Dash(__name__)
app.title = "Customer Segmentation Dashboard | Fares Shawat"
server = app.server  # needed for gunicorn / Railway

app.index_string = """
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            body { margin: 0; background-color: #0A1F44; }

            ::-webkit-scrollbar { width: 8px; height: 8px; }
            ::-webkit-scrollbar-track { background: #0A1F44; }
            ::-webkit-scrollbar-thumb { background: #F5A623; border-radius: 4px; }

            /* Dropdown */
            .Select-control, .Select-menu-outer, .Select--single > .Select-control .Select-value,
            div[class*="control"] {
                background-color: #12294F !important;
                border: 1px solid #2E4370 !important;
                border-radius: 8px !important;
                color: #FFFFFF !important;
                box-shadow: none !important;
            }
            div[class*="control"]:hover { border-color: #F5A623 !important; }
            div[class*="menu"] {
                background-color: #12294F !important;
                border: 1px solid #2E4370 !important;
                border-radius: 8px !important;
                overflow: hidden;
            }
            div[class*="option"] {
                background-color: #12294F !important;
                color: #FFFFFF !important;
            }
            div[class*="option"]:hover {
                background-color: #1C3A66 !important;
            }
            div[class*="singleValue"] { color: #FFFFFF !important; }
            div[class*="placeholder"] { color: #8B96A8 !important; }
            input { color: #FFFFFF !important; }

            /* Cards hover lift */
            .kpi-card, .panel-card {
                transition: transform 0.18s ease, box-shadow 0.18s ease;
            }
            .kpi-card:hover, .panel-card:hover {
                transform: translateY(-3px);
                box-shadow: 0 10px 26px rgba(245, 166, 35, 0.15) !important;
            }

            table tr:hover {
                background-color: #16305A !important;
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
"""

CARD_STYLE = {
    "backgroundColor": NAVY_LIGHT,
    "borderRadius": "14px",
    "padding": "22px",
    "border": "1px solid #1E3A66",
    "boxShadow": "0 6px 20px rgba(0,0,0,0.4)",
}

KPI_STYLE = {
    "backgroundColor": NAVY_LIGHT,
    "borderRadius": "14px",
    "padding": "20px 18px",
    "textAlign": "center",
    "flex": "1",
    "minWidth": "180px",
    "border": "1px solid #1E3A66",
    "borderTop": f"3px solid {GOLD}",
    "boxShadow": "0 6px 20px rgba(0,0,0,0.4)",
}


def kpi_card(title, value, subtitle=""):
    return html.Div(
        [
            html.Div(
                title.upper(),
                style={"color": GREY, "fontSize": "11px", "marginBottom": "8px", "letterSpacing": "0.5px"},
            ),
            html.Div(value, style={"color": GOLD, "fontSize": "32px", "fontWeight": "800", "lineHeight": "1"}),
            html.Div(subtitle, style={"color": GREY, "fontSize": "12px", "marginTop": "6px"}),
        ],
        className="kpi-card",
        style=KPI_STYLE,
    )


app.layout = html.Div(
    style={
        "backgroundColor": NAVY,
        "minHeight": "100vh",
        "fontFamily": "'Segoe UI', Arial, sans-serif",
        "padding": "28px 32px",
    },
    children=[
        # Header
        html.Div(
            [
                html.Div(
                    [
                        html.H1(
                            "Customer Segmentation Dashboard",
                            style={"color": WHITE, "margin": "0", "fontSize": "26px", "fontWeight": "700"},
                        ),
                        html.P(
                            "Unsupervised clustering of mall customers by income & spending behavior",
                            style={"color": GREY, "margin": "6px 0 0 0", "fontSize": "14px"},
                        ),
                    ]
                ),
                html.Div(
                    "Built by Fares Mohammed — Data Scientist & ML Trainee",
                    style={"color": GOLD, "fontSize": "13px", "alignSelf": "center"},
                ),
            ],
            style={
                "display": "flex",
                "justifyContent": "space-between",
                "alignItems": "center",
                "marginBottom": "24px",
                "flexWrap": "wrap",
                "gap": "10px",
            },
        ),
        # KPI row
        html.Div(
            [
                kpi_card("Total Customers", f"{len(df)}", "in dataset"),
                kpi_card("Segments Found", "5", "via KMeans clustering"),
                kpi_card("Silhouette Score", f"{sil_score:.2f}", "cluster quality (-1 to 1)"),
                kpi_card(
                    "Avg. Spending Score",
                    f"{df['Spending Score (1-100)'].mean():.0f}",
                    "across all customers",
                ),
            ],
            style={"display": "flex", "flexWrap": "wrap", "gap": "8px", "marginBottom": "24px"},
        ),
        # Controls + main chart
        html.Div(
            [
                html.Div(
                    [
                        html.Label(
                            "Filter by segment:",
                            style={"color": WHITE, "fontSize": "13px", "marginBottom": "8px", "display": "block"},
                        ),
                        dcc.Dropdown(
                            id="segment-filter",
                            options=[{"label": "All Segments", "value": "all"}]
                            + [
                                {"label": CLUSTER_LABELS[c], "value": c}
                                for c in sorted(CLUSTER_LABELS.keys())
                            ],
                            value="all",
                            clearable=False,
                            searchable=False,
                            style={"fontSize": "13px"},
                        ),
                        html.Div(
                            "Choose a segment to highlight it across every chart on this page.",
                            style={"color": GREY, "fontSize": "11.5px", "marginTop": "14px", "lineHeight": "1.5"},
                        ),
                    ],
                    className="panel-card",
                    style={**CARD_STYLE, "width": "260px", "flexShrink": "0"},
                ),
                html.Div(
                    dcc.Graph(id="scatter-plot", config={"displayModeBar": False}),
                    className="panel-card",
                    style={**CARD_STYLE, "flex": "1", "minWidth": "320px"},
                ),
            ],
            style={"display": "flex", "gap": "16px", "marginBottom": "16px", "flexWrap": "wrap"},
        ),
        # Bottom row: bar chart + table
        html.Div(
            [
                html.Div(
                    dcc.Graph(id="bar-chart", config={"displayModeBar": False}),
                    className="panel-card",
                    style={**CARD_STYLE, "flex": "1", "minWidth": "320px"},
                ),
                html.Div(
                    [
                        html.H3(
                            "Segment Summary",
                            style={
                                "color": WHITE,
                                "fontSize": "16px",
                                "marginTop": "0",
                                "marginBottom": "14px",
                                "borderBottom": f"2px solid {GOLD}",
                                "paddingBottom": "10px",
                                "display": "inline-block",
                            },
                        ),
                        html.Div(id="summary-table"),
                    ],
                    className="panel-card",
                    style={**CARD_STYLE, "flex": "1", "minWidth": "320px"},
                ),
            ],
            style={"display": "flex", "gap": "16px", "flexWrap": "wrap"},
        ),
        html.Div(
            "Data: Mall Customer Segmentation Data (Kaggle) — Demo dashboard for portfolio purposes.",
            style={"color": GREY, "fontSize": "11px", "marginTop": "24px", "textAlign": "center"},
        ),
    ],
)


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------
@app.callback(
    Output("scatter-plot", "figure"),
    Output("bar-chart", "figure"),
    Output("summary-table", "children"),
    Input("segment-filter", "value"),
)
def update_dashboard(selected_segment):
    filtered = df if selected_segment == "all" else df[df["Cluster"] == selected_segment]

    # Scatter plot
    fig_scatter = go.Figure()
    for c in sorted(df["Cluster"].unique()):
        sub = df[df["Cluster"] == c]
        visible = True if selected_segment == "all" else (c == selected_segment)
        fig_scatter.add_trace(
            go.Scatter(
                x=sub["Annual Income (k$)"],
                y=sub["Spending Score (1-100)"],
                mode="markers",
                name=CLUSTER_LABELS[c],
                marker=dict(size=10, color=CLUSTER_COLORS[c], opacity=1.0 if visible else 0.12),
                hovertemplate="Income: %{x}k<br>Spending: %{y}<extra>" + CLUSTER_LABELS[c] + "</extra>",
            )
        )
    fig_scatter.update_layout(
        title=dict(text="Income vs. Spending Score by Segment", font=dict(size=16, color=WHITE)),
        template="plotly_dark",
        paper_bgcolor=NAVY_LIGHT,
        plot_bgcolor=NAVY_LIGHT,
        font=dict(color=WHITE, size=12),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.22,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11),
        ),
        xaxis=dict(title="Annual Income (k$)", gridcolor="#1E3A66", zerolinecolor="#1E3A66"),
        yaxis=dict(title="Spending Score (1-100)", gridcolor="#1E3A66", zerolinecolor="#1E3A66"),
        margin=dict(t=55, l=10, r=10, b=95),
        height=460,
        hoverlabel=dict(bgcolor=NAVY, font_size=12, bordercolor=GOLD),
    )

    # Bar chart: avg spending score per segment
    bar_df = cluster_summary.copy()
    bar_colors = [
        CLUSTER_COLORS[c] if (selected_segment == "all" or c == selected_segment) else "#3A4A66"
        for c in bar_df["Cluster"]
    ]
    fig_bar = go.Figure(
        go.Bar(
            x=bar_df["Segment"],
            y=bar_df["Avg_Spending"],
            marker_color=bar_colors,
            text=bar_df["Avg_Spending"],
            textposition="outside",
        )
    )
    fig_bar.update_layout(
        title=dict(text="Avg. Spending Score by Segment", font=dict(size=16, color=WHITE)),
        template="plotly_dark",
        paper_bgcolor=NAVY_LIGHT,
        plot_bgcolor=NAVY_LIGHT,
        font=dict(color=WHITE, size=11),
        margin=dict(t=55, l=10, r=10, b=110),
        height=400,
        xaxis=dict(tickangle=-15, gridcolor="#1E3A66"),
        yaxis=dict(gridcolor="#1E3A66", zerolinecolor="#1E3A66"),
        hoverlabel=dict(bgcolor=NAVY, font_size=12, bordercolor=GOLD),
        bargap=0.35,
    )
    fig_bar.update_traces(marker_line_width=0, textfont=dict(color=WHITE, size=11))

    # Summary table
    header = html.Tr(
        [
            html.Th("Segment", style={"textAlign": "left", "padding": "6px", "color": GOLD}),
            html.Th("N", style={"padding": "6px", "color": GOLD}),
            html.Th("Avg Income", style={"padding": "6px", "color": GOLD}),
            html.Th("Avg Spending", style={"padding": "6px", "color": GOLD}),
            html.Th("Avg Age", style={"padding": "6px", "color": GOLD}),
        ]
    )
    rows = []
    for _, r in cluster_summary.iterrows():
        highlight = selected_segment == "all" or r["Cluster"] == selected_segment
        rows.append(
            html.Tr(
                [
                    html.Td(r["Segment"], style={"padding": "6px", "fontSize": "12px"}),
                    html.Td(int(r["Count"]), style={"padding": "6px", "textAlign": "center"}),
                    html.Td(f"{r['Avg_Income']:.0f}k", style={"padding": "6px", "textAlign": "center"}),
                    html.Td(f"{r['Avg_Spending']:.0f}", style={"padding": "6px", "textAlign": "center"}),
                    html.Td(f"{r['Avg_Age']:.0f}", style={"padding": "6px", "textAlign": "center"}),
                ],
                style={
                    "color": WHITE if highlight else GREY,
                    "borderBottom": "1px solid #223357",
                },
            )
        )

    table = html.Table([header] + rows, style={"width": "100%", "borderCollapse": "collapse", "fontSize": "13px"})

    return fig_scatter, fig_bar, table


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8050))
    app.run(host="0.0.0.0", port=port, debug=False)
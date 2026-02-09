"""
Live Dashboard — Plotly Dash Real-Time Monitoring

Provides a web-based dashboard for monitoring:
    - Current regime and microstructure signals
    - Open positions and P&L
    - Portfolio Greeks
    - Drawdown chart
    - Trade history
"""

import dash
from dash import html, dcc, dash_table
from dash.dependencies import Input, Output
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import os
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

app = dash.Dash(__name__, title="OptionsPro Dashboard")

app.layout = html.Div([
    # Header
    html.Div([
        html.H1("OptionsPro — Live Trading Dashboard"),
        html.Div(id="last-update", style={"color": "#888"}),
    ], style={"textAlign": "center", "padding": "20px"}),

    # Auto-refresh
    dcc.Interval(id="interval", interval=60_000, n_intervals=0),

    # Top Row: Regime + Key Metrics
    html.Div([
        html.Div([
            html.H3("Current Regime"),
            html.Div(id="regime-display", style={"fontSize": "48px", "fontWeight": "bold"}),
            html.Div(id="regime-confidence"),
        ], style={"width": "25%", "display": "inline-block", "textAlign": "center"}),

        html.Div([
            html.H3("VIX"),
            html.Div(id="vix-display", style={"fontSize": "48px", "fontWeight": "bold"}),
        ], style={"width": "25%", "display": "inline-block", "textAlign": "center"}),

        html.Div([
            html.H3("Portfolio Value"),
            html.Div(id="portfolio-value", style={"fontSize": "36px"}),
            html.Div(id="daily-pnl"),
        ], style={"width": "25%", "display": "inline-block", "textAlign": "center"}),

        html.Div([
            html.H3("Drawdown"),
            html.Div(id="drawdown-display", style={"fontSize": "36px"}),
            html.Div(id="circuit-breaker-status"),
        ], style={"width": "25%", "display": "inline-block", "textAlign": "center"}),
    ], style={"padding": "20px"}),

    # Middle Row: Microstructure + Positions
    html.Div([
        html.Div([
            html.H3("Microstructure Signals"),
            html.Div(id="gamma-regime"),
            html.Div(id="iv-rank"),
            html.Div(id="flow-direction"),
            html.Div(id="synthesis-action"),
        ], style={"width": "30%", "display": "inline-block", "verticalAlign": "top", "padding": "10px"}),

        html.Div([
            html.H3("Open Positions"),
            dash_table.DataTable(
                id="positions-table",
                columns=[
                    {"name": "ID", "id": "id"},
                    {"name": "Strategy", "id": "strategy"},
                    {"name": "Underlying", "id": "underlying"},
                    {"name": "Bucket", "id": "bucket"},
                    {"name": "P&L", "id": "pnl"},
                    {"name": "P&L %", "id": "pnl_pct"},
                    {"name": "DTE", "id": "dte"},
                ],
                style_cell={"textAlign": "left", "padding": "5px"},
                style_data_conditional=[
                    {"if": {"filter_query": "{pnl} > 0"}, "color": "green"},
                    {"if": {"filter_query": "{pnl} < 0"}, "color": "red"},
                ],
            ),
        ], style={"width": "70%", "display": "inline-block", "verticalAlign": "top", "padding": "10px"}),
    ]),

    # Bottom Row: Charts
    html.Div([
        html.Div([
            dcc.Graph(id="equity-chart"),
        ], style={"width": "50%", "display": "inline-block"}),

        html.Div([
            dcc.Graph(id="drawdown-chart"),
        ], style={"width": "50%", "display": "inline-block"}),
    ]),

], style={"fontFamily": "monospace", "maxWidth": "1400px", "margin": "0 auto"})


@app.callback(
    Output("last-update", "children"),
    Input("interval", "n_intervals"),
)
def update_timestamp(_):
    return f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"


@app.callback(
    Output("regime-display", "children"),
    Input("interval", "n_intervals"),
)
def update_regime(_):
    # In production, read from shared state or database
    return "Bull"


@app.callback(
    Output("vix-display", "children"),
    Input("interval", "n_intervals"),
)
def update_vix(_):
    return "20.5"


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8050, debug=False)

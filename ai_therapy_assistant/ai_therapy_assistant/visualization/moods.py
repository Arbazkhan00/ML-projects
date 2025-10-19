from __future__ import annotations

import pandas as pd
import plotly.express as px


def mood_trend_chart(df: pd.DataFrame):
    if df.empty:
        return px.line(title="No data yet")
    # Ensure datetime dtype for created_at
    if "created_at" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["created_at"]):
        df = df.copy()
        created = pd.to_datetime(df["created_at"], errors="coerce")
        # Drop timezone info if present to avoid mixed tz issues
        if pd.api.types.is_datetime64tz_dtype(created):
            created = created.dt.tz_localize(None)
        df["created_at"] = created
    dfg = (
        df.assign(day=lambda d: d["created_at"].dt.date)
        .groupby("day", as_index=False)["sentiment_score"].mean()
    )
    fig = px.line(dfg, x="day", y="sentiment_score", title="Average Sentiment by Day")
    fig.update_yaxes(range=[-1, 1])
    return fig

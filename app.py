"""
Streamlit dashboard: suspicion ratio bars (2019-2020 vs 2021), sidebar meter
picker, and trained-period transparency heatmap.

Run:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Smart Meter — Suspicion ratio",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = Path(__file__).resolve().parent
RANKINGS_2019_2020 = PROJECT_ROOT / "meter_rankings.csv"
RANKINGS_2021 = PROJECT_ROOT / "meter_rankings_2021.csv"
FEATURES_TRAINED = PROJECT_ROOT / "scored_features.parquet"
ARTIFACTS_PATH = PROJECT_ROOT / "artifacts" / "baseline_if_artifacts.joblib"


@st.cache_data(show_spinner="Loading IsolationForest artifacts…")
def load_if_artifacts() -> dict | None:
    """Training bundle: model, preprocessors, and frozen anomaly threshold."""
    if not ARTIFACTS_PATH.is_file():
        return None
    bundle = joblib.load(ARTIFACTS_PATH)
    model = bundle.get("model")
    out: dict = {
        "anomaly_threshold": float(bundle["anomaly_threshold"]),
    }
    if model is not None:
        for attr in (
            "n_estimators",
            "contamination",
            "max_samples",
            "max_features",
            "bootstrap",
            "random_state",
            "n_jobs",
        ):
            if hasattr(model, attr):
                out[attr] = getattr(model, attr)
    return out


@st.cache_data(show_spinner="Loading rankings and trained features…")
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    trained_raw = pd.read_csv(RANKINGS_2019_2020)
    tested_raw = pd.read_csv(RANKINGS_2021)
    for df in (trained_raw, tested_raw):
        if "meter_id" not in df.columns or "suspicion_ratio" not in df.columns:
            raise ValueError("Rankings CSVs must have meter_id and suspicion_ratio")

    trained = trained_raw.sort_values("suspicion_ratio", ascending=False).reset_index(drop=True)
    tested = tested_raw.sort_values("suspicion_ratio", ascending=False).reset_index(drop=True)

    features_trained = pd.read_parquet(FEATURES_TRAINED)
    features_trained["timestamp"] = pd.to_datetime(
        features_trained["timestamp"], errors="coerce"
    )

    meter_ids = sorted(trained_raw["meter_id"].astype(str).unique().tolist())
    return trained, tested, features_trained, meter_ids


def _suspicion_bars(df: pd.DataFrame, title: str, color: str) -> go.Figure:
    has_hours = "total_hours" in df.columns and "flagged_hours" in df.columns
    bar = go.Bar(
        x=df["meter_id"].astype(str),
        y=df["suspicion_ratio"].astype(float),
        marker_color=color,
    )
    if has_hours and len(df) > 0:
        bar.customdata = df[["total_hours", "flagged_hours"]].to_numpy()
        bar.hovertemplate = (
            "<b>%{x}</b><br>"
            "Suspicion ratio: %{y:.2f}%<br>"
            "Total hours: %{customdata[0]:,}<br>"
            "Flagged hours: %{customdata[1]:,}"
            "<extra></extra>"
        )
    else:
        bar.hovertemplate = "<b>%{x}</b><br>Suspicion ratio: %{y:.2f}%<extra></extra>"
    fig = go.Figure(bar)
    fig.update_layout(
        title=title,
        xaxis_title="meter_id (highest suspicion first)",
        yaxis_title="Suspicion ratio (%)",
        height=480,
        margin=dict(l=20, r=20, t=60, b=100),
        showlegend=False,
    )
    fig.update_xaxes(tickangle=-55)
    return fig


def _row_for_meter(df: pd.DataFrame, meter_id: str) -> pd.Series | None:
    m = df.loc[df["meter_id"].astype(str) == str(meter_id)]
    return None if m.empty else m.iloc[0]


def _suspicion_rank_desc(df_sorted: pd.DataFrame, meter_id: str) -> int | None:
    """1 = highest suspicion in this sorted frame."""
    hit = df_sorted.index[df_sorted["meter_id"].astype(str) == str(meter_id)]
    if len(hit) == 0:
        return None
    return int(hit[0]) + 1


def main() -> None:
    trained, tested, features_trained, meter_ids = load_data()
    artifacts = load_if_artifacts()

    st.sidebar.header("Meter")
    if not meter_ids:
        st.error("No meters in rankings.")
        st.stop()
    selected_meter = st.sidebar.selectbox("Meter ID", meter_ids, index=0)

    row_tr = _row_for_meter(trained, selected_meter)
    row_te = _row_for_meter(tested, selected_meter)
    rank_tr = _suspicion_rank_desc(trained, selected_meter)
    rank_te = _suspicion_rank_desc(tested, selected_meter)

    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**Suspicion — `{selected_meter}`**")
    if row_tr is not None:
        st.sidebar.metric(
            "2019–2020 suspicion",
            f"{float(row_tr['suspicion_ratio']):.2f}%",
            help=f"Rank {rank_tr} of {len(trained)} by suspicion (bars: high → low).",
        )
        st.sidebar.caption(
            f"Flagged {int(row_tr['flagged_hours']):,} / {int(row_tr['total_hours']):,} h"
        )
    if row_te is not None:
        d_pp = None
        if row_tr is not None:
            d_pp = float(row_te["suspicion_ratio"]) - float(row_tr["suspicion_ratio"])
        st.sidebar.metric(
            "2021 suspicion",
            f"{float(row_te['suspicion_ratio']):.2f}%",
            delta=None if d_pp is None else f"{d_pp:+.2f} pp vs train",
            delta_color="inverse",
            help=f"Rank {rank_te} of {len(tested)} by suspicion in 2021.",
        )
        st.sidebar.caption(
            f"Flagged {int(row_te['flagged_hours']):,} / {int(row_te['total_hours']):,} h"
        )
    else:
        st.sidebar.warning("No 2021 row for this meter.")

    st.sidebar.markdown("---")
    st.sidebar.metric("Meters (2019–2020)", len(trained))
    st.sidebar.metric("Meters (2021)", len(tested))
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Anomaly threshold**")
    if artifacts is None:
        st.sidebar.warning(
            f"Artifacts not found at `{ARTIFACTS_PATH}`. "
            "Run `combine_smart_meter_baseline.py` to generate them."
        )
    else:
        thr = artifacts["anomaly_threshold"]
        st.sidebar.metric(
            "Training (5th pct, train scores)",
            f"{thr:.6f}",
            help=(
                "Computed on 2019–2020 hourly windows after fit: "
                "5th percentile of IsolationForest.decision_function."
            ),
        )
        st.sidebar.metric(
            "Testing (2021, frozen)",
            f"{thr:.6f}",
            help=(
                "Same numeric value loaded from disk and applied to 2021 scores. "
                "2021 data is not used to refit or recompute this cutoff."
            ),
        )

    st.title("Suspicion ratio by meter")
    st.caption(
        "Each bar is `flagged_hours / total_hours × 100`. Order is descending: "
        "left-most meters have the highest share of suspicious hourly windows. "
        "Use the sidebar to pick a meter for the transparency heatmap (trained "
        "2019–2020 data only)."
    )

    st.subheader(f"Selected meter: `{selected_meter}`")
    sel_l, sel_r = st.columns(2)
    with sel_l:
        st.markdown("**2019–2020 (trained)**")
        if row_tr is None:
            st.warning("No trained ranking row (unexpected).")
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("Suspicion ratio", f"{float(row_tr['suspicion_ratio']):.2f}%")
            m2.metric("Rank (high → low)", f"#{rank_tr} / {len(trained)}")
            m3.metric(
                "Mean IF score",
                f"{float(row_tr['mean_anomaly_score']):.4f}"
                if "mean_anomaly_score" in row_tr.index
                else "—",
            )
            st.caption(
                f"Flagged hours: **{int(row_tr['flagged_hours']):,}** · "
                f"Total hours: **{int(row_tr['total_hours']):,}**"
            )
    with sel_r:
        st.markdown("**2021 (tested)**")
        if row_te is None:
            st.warning("Meter inactive / not present in 2021 rankings.")
        else:
            d_pp = None
            if row_tr is not None:
                d_pp = float(row_te["suspicion_ratio"]) - float(row_tr["suspicion_ratio"])
            n1, n2, n3 = st.columns(3)
            n1.metric(
                "Suspicion ratio",
                f"{float(row_te['suspicion_ratio']):.2f}%",
                delta=None if d_pp is None else f"{d_pp:+.2f} pp",
                delta_color="inverse",
            )
            n2.metric("Rank (high → low)", f"#{rank_te} / {len(tested)}")
            n3.metric(
                "Mean IF score",
                f"{float(row_te['mean_anomaly_score']):.4f}"
                if "mean_anomaly_score" in row_te.index
                else "—",
            )
            st.caption(
                f"Flagged hours: **{int(row_te['flagged_hours']):,}** · "
                f"Total hours: **{int(row_te['total_hours']):,}**"
            )

    st.markdown("---")

    if artifacts is not None:
        thr = artifacts["anomaly_threshold"]
        t1, t2, t3 = st.columns([1, 1, 2])
        with t1:
            st.metric(
                "Training threshold",
                f"{thr:.6f}",
                help="5th percentile of decision_function on 2019–2020 (after model fit).",
            )
        with t2:
            st.metric(
                "Threshold applied on 2021 testing",
                f"{thr:.6f}",
                help="Frozen from training; validate_2021 uses .transform() + this cutoff.",
            )
        with t3:
            st.info(
                "Both numbers are identical by design: the testing pipeline loads "
                "`anomaly_threshold` from `artifacts/baseline_if_artifacts.joblib` "
                "and flags `is_suspicious` when `anomaly_score < threshold`."
            )

    st.markdown("---")
    with st.expander("Isolation Forest — analysis & methodology", expanded=False):
        st.markdown(
            """
### What this model does

We use **scikit-learn’s `IsolationForest`**: an **unsupervised** ensemble that
learns to isolate “hard to reach” points in feature space. It does **not**
need labeled fraud; it scores each hourly window relative to the bulk of
normal-looking traffic on the **2019–2020** training set.

### Features and preprocessing

Hourly aggregates (voltage/current/frequency stats, `kwh_delta`,
`decoupling_score`, calendar flags) are passed through **`SimpleImputer`**
(median) and **`StandardScaler`**, both **fit on training only**. For 2021,
only **`.transform()`** is applied so the model sees features in the same
scale as during training.

### Score and threshold

- **`decision_function(X)`** → our `anomaly_score`. In sklearn, **lower**
  values are **more anomalous** (more “outlier-like”), higher values are more
  typical of the training distribution.
- **Training threshold:** the **5th percentile** of `anomaly_score` on the
  **training** hourly windows. That pins roughly the **bottom 5%** of scores
  as suspicious on the period used to fit the forest.
- **Testing threshold:** the **same scalar** saved with the joblib bundle.
  It is **not** recomputed on 2021, so you can see **distribution shift** when
  the share of flagged 2021 hours differs from ~5%.

### Hyperparameters (from saved model)

Below are the values stored in the trained artifact (when available):
            """
        )
        if artifacts is None:
            st.markdown("*Artifacts not loaded — run the baseline script first.*")
        else:
            rows = []
            for key in (
                "n_estimators",
                "contamination",
                "max_samples",
                "max_features",
                "bootstrap",
                "random_state",
                "n_jobs",
            ):
                if key in artifacts:
                    rows.append(f"| `{key}` | `{artifacts[key]}` |")
            if rows:
                st.markdown("| Parameter | Value |\n|---|---|\n" + "\n".join(rows))
            st.markdown(
                f"\n**Saved cutoff:** `anomaly_threshold` = **{artifacts['anomaly_threshold']:.6f}**  \n"
                "**Rule:** `is_suspicious = (anomaly_score < anomaly_threshold)`."
            )

        st.markdown(
            """
### How to read the dashboard

- **Bar charts:** suspicion **ratio** = flagged hours ÷ total hours × 100
  (depends on the frozen threshold above).
- **Heatmap:** only **trained** windows with `is_suspicious == True`, by
  month and hour — useful to see *when* a meter tends to land in the tail of
  the training score distribution.

### Limits

Isolation Forest is sensitive to **covariate shift** (2021 hardware, grid,
or seasonality may differ). A higher or lower flagged share in 2021 does not
by itself prove theft; it motivates investigation alongside domain context.
            """
        )

    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(
            _suspicion_bars(
                trained,
                "2019–2020 (trained baseline)",
                "#2E86AB",
            ),
            use_container_width=True,
        )
    with col_b:
        st.plotly_chart(
            _suspicion_bars(
                tested,
                "2021 (tested)",
                "#E94F37",
            ),
            use_container_width=True,
        )

    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Meters (2019–2020)", len(trained))
    c2.metric("Meters (2021)", len(tested))
    c3.metric(
        "Highest suspicion (2019–2020)",
        f"{float(trained['suspicion_ratio'].iloc[0]):.2f}%"
        if len(trained)
        else "—",
    )
    c4.metric(
        "Highest suspicion (2021)",
        f"{float(tested['suspicion_ratio'].iloc[0]):.2f}%"
        if len(tested)
        else "—",
    )

    st.markdown("---")
    st.subheader("Transparency heatmap — trained (2019–2020)")
    st.caption(
        f"Suspicious hourly windows for **{selected_meter}** by month and hour "
        "(trained `scored_features.parquet` only)."
    )

    sub = features_trained.loc[
        (features_trained["meter_id"] == selected_meter)
        & (features_trained["is_suspicious"])
    ].copy()
    if sub.empty:
        st.info(
            f"No suspicious hourly windows for meter `{selected_meter}` in the "
            "trained period."
        )
    else:
        sub["Hour"] = sub["timestamp"].dt.hour
        sub["Month"] = sub["timestamp"].dt.month
        grouped = (
            sub.groupby(["Month", "Hour"], as_index=False)
            .size()
            .rename(columns={"size": "Count"})
        )
        heat_fig = px.density_heatmap(
            grouped,
            x="Hour",
            y="Month",
            z="Count",
            histfunc="sum",
            nbinsx=24,
            nbinsy=12,
            color_continuous_scale="Reds",
            title=(
                f"Trained-period anomaly calendar — {selected_meter} "
                f"(flagged hours: {int(grouped['Count'].sum()):,})"
            ),
        )
        heat_fig.update_xaxes(dtick=1, range=[-0.5, 23.5], title="Hour of day")
        heat_fig.update_yaxes(
            dtick=1, range=[0.5, 12.5], autorange="reversed", title="Month"
        )
        heat_fig.update_layout(
            height=460,
            margin=dict(l=20, r=20, t=60, b=20),
            coloraxis_colorbar=dict(title="Count"),
        )
        st.plotly_chart(heat_fig, use_container_width=True)


if __name__ == "__main__":
    main()

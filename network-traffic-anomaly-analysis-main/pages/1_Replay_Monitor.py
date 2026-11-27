
import time

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from utils import (
    load_production_pipeline,
    load_replay_records,
    load_data,
    predict_production_window
)

from scripts.config import (
    CATEGORY_COLORS,
    PROCESSED_DIR
)


st.set_page_config(
    page_title="Replay Monitor",
    page_icon="📈",
    layout="wide"
)


# ==========================================================
# Styling
# ==========================================================

st.markdown("""
<style>
    .main {
        background-color: #FFFFFF;
    }

    .stMetric {
        background-color: #F8F9FA;
        padding: 10px;
        border-radius: 8px;
        border: 1px solid #E9ECEF;
    }

    h1, h2, h3 {
        color: #212529;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================================
# Header
# ==========================================================

st.title("📈 Replay Monitor")

st.markdown(
    "Replaying the official UNSW-NB15 test dataset "
    "through the improved three-stage detection pipeline."
)

st.caption(
    "Isolation Forest → Random Forest → "
    "Optimized XGBoost"
)


# ==========================================================
# Load resources
# ==========================================================

(
    s1_model,
    scaler,
    s2_model,
    model_threshold,
    stage3

) = load_production_pipeline()

df_windowed, _, _, expected_cols = load_data()

raw_records = load_replay_records()

feature_cols = [
    col for col in expected_cols
    if col not in [
        "window_id",
        "window_attack"
    ]
]

window_size = stage3.window_size

df_windowed = (
    df_windowed
    .sort_values("window_id")
    .reset_index(drop=True)
)

if not df_windowed["window_id"].is_unique:

    st.error("Duplicate parent window IDs.")

    st.stop()

if df_windowed["window_id"].tolist() != list(
    range(len(df_windowed))
):

    st.error("Unexpected parent window IDs.")

    st.stop()

expected_windows = (
    len(raw_records) + window_size - 1
) // window_size

if len(df_windowed) != expected_windows:

    st.error(
        "Raw record and parent window alignment failed."
    )

    st.stop()


# ==========================================================
# Category colors
# ==========================================================

category_colors = {

    **CATEGORY_COLORS,

    "Analysis": "#795548",
    "Backdoor": "#E83E8C",
    "Reconnaissance": "#17A2B8",
    "Shellcode": "#6610F2",
    "Worms": "#343A40",
    "Unclassified attack": "#6C757D"
}


# ==========================================================
# Main metrics
# ==========================================================

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Windows",
    len(df_windowed)
)

col2.metric(
    "Actual Attack Windows",
    int(df_windowed["window_attack"].sum())
)

s1_placeholder = col3.empty()

s2_placeholder = col4.empty()

s1_placeholder.metric(
    "Stage 1 Flags", 0
)

s2_placeholder.metric(
    "Final Alerts", 0
)


# ==========================================================
# Replay controls
# ==========================================================

st.markdown("---")

c1, c2, c3 = st.columns([1, 1, 2])

speed = c1.slider(
    "Replay Speed",
    1,
    40,
    15
)

n_display = c2.slider(
    "History Window",
    20,
    100,
    50
)

start = c3.button(
    "Start Replay Simulation",
    type="primary",
    use_container_width=True
)

progress = st.progress(0)

st.markdown("---")


# ==========================================================
# Detection metrics
# ==========================================================

m1, m2, m3, m4 = st.columns(4)

tp_placeholder = m1.empty()
fp_placeholder = m2.empty()
tn_placeholder = m3.empty()
fn_placeholder = m4.empty()


# ==========================================================
# Chart placeholders
# ==========================================================

chart_col, right_col = st.columns([3, 2])

with chart_col:

    chart_placeholder = st.empty()

with right_col:

    table_placeholder = st.empty()

    pie_placeholder = st.empty()

status_placeholder = st.empty()


# ==========================================================
# Replay simulation
# ==========================================================

if start:

    history = []

    s1_flags = 0
    s2_alerts = 0

    tp = 0
    fp = 0
    tn = 0
    fn = 0

    cat_counts = {

        category: 0

        for category in stage3.classes

        if category != "Normal"
    }

    cat_counts["Unclassified attack"] = 0

    for i, row in df_windowed.iterrows():

        parent_id = int(row["window_id"])

        window_row = df_windowed.iloc[[i]]

        # Retrieve original records belonging
        # to the current parent window.

        start_record = parent_id * window_size

        end_record = min(
            start_record + window_size,
            len(raw_records)
        )

        window_records = raw_records.iloc[
            start_record:end_record
        ]

        # Run the actual three-stage pipeline.

        result = predict_production_window(

            window_row,
            feature_cols,
            scaler,
            s1_model,
            s2_model,
            stage3,
            window_records,
            model_threshold
        )

        score = result["score"]
        threshold = result["threshold"]

        s1 = result["stage1"]
        s2 = result["final"]

        category = result["category"]

        confidence = result["confidence"]

        actual = int(row["window_attack"])

        # Count predictions independently
        # from ground-truth labels.

        s1_flags += s1

        s2_alerts += s2

        # Correct binary verdict.

        if s2 == 1 and actual == 1:

            tp += 1

            verdict = "True Positive"

        elif s2 == 1 and actual == 0:

            fp += 1

            verdict = "False Positive"

        elif s2 == 0 and actual == 1:

            fn += 1

            verdict = "Missed Attack"

        else:

            tn += 1

            if s1 == 1:

                verdict = "False Alarm Blocked"

            else:

                verdict = "Normal"

        # Count every confirmed alert category.

        if s2 == 1:

            cat_counts[category] = (
                cat_counts.get(category, 0) + 1
            )

        history.append({

            "window_id": parent_id,

            "score": score,

            "stage1": s1,

            "final": s2,

            "actual": actual,

            "category": category,

            "confidence": confidence,

            "verdict": verdict
        })

        # Update metrics.

        s1_placeholder.metric(
            "Stage 1 Flags",
            s1_flags
        )

        s2_placeholder.metric(
            "Final Alerts",
            s2_alerts
        )

        tp_placeholder.metric(
            "True Positives", tp
        )

        fp_placeholder.metric(
            "False Positives", fp
        )

        tn_placeholder.metric(
            "True Negatives", tn
        )

        fn_placeholder.metric(
            "False Negatives", fn
        )

        progress.progress(
            (i + 1) / len(df_windowed)
        )

        # Display recent history.

        df_display = pd.DataFrame(
            history[-n_display:]
        )

        # ==================================================
        # Suspicion score chart
        # ==================================================

        fig = go.Figure()

        fig.add_trace(go.Scatter(

            x=df_display["window_id"],

            y=df_display["score"],

            mode="lines",

            name="Suspicion Score",

            line=dict(
                color="#007BFF",
                width=2
            )
        ))

        fig.add_hline(

            y=threshold,

            line_dash="dash",

            line_color="#FFC107",

            annotation_text="Threshold"
        )

        # Confirmed alerts by category.

        confirmed = df_display[
            df_display["final"] == 1
        ]

        for cat in confirmed["category"].unique():

            alerts = confirmed[
                confirmed["category"] == cat
            ]

            fig.add_trace(go.Scatter(

                x=alerts["window_id"],

                y=alerts["score"],

                mode="markers",

                name=cat,

                marker=dict(

                    color=category_colors.get(
                        cat,
                        "#DC3545"
                    ),

                    size=10,

                    symbol="circle"
                )
            ))

        # Correctly blocked false alarms.

        blocked = df_display[

            (df_display["stage1"] == 1) &

            (df_display["final"] == 0) &

            (df_display["actual"] == 0)
        ]

        if not blocked.empty:

            fig.add_trace(go.Scatter(

                x=blocked["window_id"],

                y=blocked["score"],

                mode="markers",

                name="False Alarm Blocked",

                marker=dict(

                    color="#28A745",

                    size=12,

                    symbol="star"
                )
            ))

        # Missed attacks.

        missed = df_display[

            (df_display["final"] == 0) &

            (df_display["actual"] == 1)
        ]

        if not missed.empty:

            fig.add_trace(go.Scatter(

                x=missed["window_id"],

                y=missed["score"],

                mode="markers",

                name="Missed Attack",

                marker=dict(

                    color="#212529",

                    size=10,

                    symbol="x"
                )
            ))

        fig.update_layout(

            height=400,

            margin=dict(
                l=0,
                r=0,
                t=20,
                b=0
            ),

            legend=dict(
                orientation="h",
                y=-0.25
            ),

            xaxis_title="Window ID",

            yaxis_title="Suspicion Score",

            plot_bgcolor="white",

            paper_bgcolor="white"
        )

        chart_placeholder.plotly_chart(
            fig,
            use_container_width=True,
            key=f"replay_chart_{i}"
        )

        # ==================================================
        # Results table
        # ==================================================

        table = df_display[[

            "window_id",

            "score",

            "category",

            "confidence",

            "verdict"

        ]].tail(15).sort_values(

            "window_id",

            ascending=False
        ).reset_index(drop=True)

        table["score"] = table["score"].round(4)

        table["confidence"] = table[
            "confidence"
        ].apply(

            lambda value:

                f"{value * 100:.2f}%"

                if pd.notna(value)

                else "—"
        )

        table = table.rename(columns={

            "window_id": "Window",

            "score": "Score",

            "category": "Category",

            "confidence": "Model Score",

            "verdict": "Verdict"
        })

        table_placeholder.dataframe(

            table,

            use_container_width=True,

            hide_index=True
        )

        # ==================================================
        # Category distribution
        # ==================================================

        active_cats = {

            category: count

            for category, count in cat_counts.items()

            if count > 0
        }

        if active_cats:

            pie_fig = px.pie(

                names=list(active_cats.keys()),

                values=list(active_cats.values()),

                color=list(active_cats.keys()),

                color_discrete_map=category_colors,

                title="Confirmed Alert Categories",

                hole=0.4
            )

            pie_fig.update_layout(

                height=280,

                margin=dict(
                    l=0,
                    r=0,
                    t=30,
                    b=0
                ),

                showlegend=True,

                paper_bgcolor="white"
            )

            pie_placeholder.plotly_chart(
                pie_fig,
                use_container_width=True,
                key=f"replay_pie_{i}"
            )

        time.sleep(1 / speed)

    # ======================================================
    # Final replay summary
    # ======================================================

    results = pd.DataFrame(history)

    blocked_false_alarms = int(

        (

            (results["stage1"] == 1) &

            (results["final"] == 0) &

            (results["actual"] == 0)

        ).sum()
    )

    accuracy = (
        (tp + tn) / len(results)
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0
    )

    fpr = (
        fp / (fp + tn)
        if fp + tn else 0
    )

    status_placeholder.success(

        f"Replay completed! "

        f"{len(results)} windows processed, "

        f"{s2_alerts} confirmed alerts, "

        f"{tp} actual attacks detected, "

        f"{blocked_false_alarms} false alarms blocked."
    )

    st.markdown("---")

    st.subheader("Final Detection Performance")

    a, b, c, d = st.columns(4)

    a.metric(
        "Binary Accuracy",
        f"{accuracy * 100:.2f}%"
    )

    b.metric(
        "Detection Recall",
        f"{recall * 100:.2f}%"
    )

    c.metric(
        "False Positive Rate",
        f"{fpr * 100:.2f}%"
    )

    d.metric(
        "False Alarms Blocked",
        blocked_false_alarms
    )

    # ======================================================
    # Official evaluation verification
    # ======================================================

    st.subheader("Production Prediction Verification")

    reference = pd.read_csv(

        PROCESSED_DIR /

        "stage3_final_parent_predictions.csv"
    )

    reference = reference.rename(columns={

        "parent_window_id": "window_id"
    })

    comparison = results.merge(

        reference[[

            "window_id",

            "stage1_pred",

            "final_pred",

            "cascade_category"

        ]],

        on="window_id",

        validate="one_to_one"
    )

    if len(comparison) != len(results):

        st.error(
            "Evaluation reference alignment failed."
        )

        st.stop()

    stage1_mismatches = int(

        (

            comparison["stage1"] !=

            comparison["stage1_pred"]

        ).sum()
    )

    stage2_mismatches = int(

        (

            comparison["final"] !=

            comparison["final_pred"]

        ).sum()
    )

    # Compare operational category labels.

    replay_categories = comparison[
        "category"
    ].where(

        comparison["final"] == 1,

        "Not flagged"
    )

    stage3_mismatches = int(

        (

            replay_categories !=

            comparison["cascade_category"]

        ).sum()
    )

    v1, v2, v3 = st.columns(3)

    v1.metric(
        "Stage 1 Mismatches",
        stage1_mismatches
    )

    v2.metric(
        "Stage 2 Mismatches",
        stage2_mismatches
    )

    v3.metric(
        "Stage 3 Mismatches",
        stage3_mismatches
    )

    if (

        stage1_mismatches == 0 and

        stage2_mismatches == 0 and

        stage3_mismatches == 0

    ):

        st.success(

            "All production replay predictions "

            "match the official evaluation."

        )

    else:

        st.error(

            "Prediction mismatches detected. "

            "Further verification required."

        )

    st.download_button(

        "Download Replay Results",

        data=results.to_csv(
            index=False
        ).encode("utf-8"),

        file_name="production_replay_results.csv",

        mime="text/csv"
    )

import streamlit as st

from components.header import render_header
from utils.models import (
    load_cluster_profiles,
    load_segmentation_models,
    predict_customer_segment,
)

PRESET_PROFILES = {
    "High-Value VIP": {"recency": 10, "frequency": 15, "monetary": 6500.0},
    "Regular buyer": {"recency": 42, "frequency": 4, "monetary": 1250.0},
    "Occasional shopper": {"recency": 55, "frequency": 2, "monetary": 380.0},
    "At-Risk lapsed": {"recency": 260, "frequency": 1, "monetary": 320.0},
}

render_header(
    title="Customer segmentation",
    subtitle="Real-time RFM cluster prediction powered by K-Means clustering",
    badge_label="4 behavioral tiers",
)

if "seg_recency" not in st.session_state:
    st.session_state.seg_recency = 30
if "seg_frequency" not in st.session_state:
    st.session_state.seg_frequency = 5
if "seg_monetary" not in st.session_state:
    st.session_state.seg_monetary = 500.0
if "seg_has_predicted" not in st.session_state:
    st.session_state.seg_has_predicted = False


def _apply_preset() -> None:
    chosen = st.session_state.get("seg_preset_pill")
    if chosen and chosen in PRESET_PROFILES:
        preset = PRESET_PROFILES[chosen]
        st.session_state["seg_recency"] = preset["recency"]
        st.session_state["seg_frequency"] = preset["frequency"]
        st.session_state["seg_monetary"] = preset["monetary"]
        st.session_state["seg_has_predicted"] = True


with st.container(border=True, key="highlight_seg_form"):
    st.subheader("Enter customer RFM metrics", icon=":material/person_search:")
    st.caption(
        "Provide Recency, Frequency, and Monetary spend to classify the customer into an RFM segment."
    )

    st.pills(
        "Load a sample customer profile",
        options=list(PRESET_PROFILES.keys()),
        key="seg_preset_pill",
        on_change=_apply_preset,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        recency = st.number_input(
            "Recency (days)",
            min_value=0,
            max_value=1000,
            step=1,
            key="seg_recency",
            help="Days since the customer's most recent order.",
        )
    with c2:
        frequency = st.number_input(
            "Frequency (purchases)",
            min_value=1,
            max_value=1000,
            step=1,
            key="seg_frequency",
            help="Total number of completed orders.",
        )
    with c3:
        monetary = st.number_input(
            "Monetary (total spend in £)",
            min_value=0.0,
            step=50.0,
            format="%.2f",
            key="seg_monetary",
            help="Cumulative order value in GBP.",
        )

    btn_col, _ = st.columns([1.4, 2.6])
    with btn_col:
        predict_clicked = st.button(
            "Predict cluster",
            type="primary",
            icon=":material/analytics:",
            width="stretch",
            key="btn_predict_cluster",
        )

if predict_clicked:
    st.session_state.seg_has_predicted = True

if st.session_state.seg_has_predicted:
    kmeans, scaler = load_segmentation_models()
    segment_meta, profile_df = load_cluster_profiles()
    prediction = predict_customer_segment(
        recency=recency,
        frequency=frequency,
        monetary=monetary,
        scaler=scaler,
        kmeans=kmeans,
        segment_meta=segment_meta,
    )

    st.space("small")

    with st.container(border=True, key="highlight_seg_result"):
        res_left, res_right = st.columns([3.2, 1.8], vertical_alignment="center")
        with res_left:
            st.caption("PREDICTED CUSTOMER SEGMENT")
            st.markdown(f"## {prediction['label']}")
            st.write(prediction["summary"])
            st.markdown(f"**Recommended action:** {prediction['strategy']}")
        with res_right:
            with st.container(horizontal_alignment="right"):
                st.badge(
                    f"Cluster #{prediction['cluster_id']} · {prediction['label']}",
                    icon=prediction["icon"],
                    color=prediction["badge_color"],
                )
                st.caption(
                    f"{prediction['customer_count']:,} customers in this segment"
                )

    st.space("small")
    st.subheader("Profile vs. segment benchmark", icon=":material/compare:")

    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Recency (days)",
        f"{int(recency)} d",
        delta=f"{prediction['delta_recency']:+.1f} d vs segment avg ({prediction['avg_recency']:.1f} d)",
        delta_color="inverse",
        border=True,
        height="stretch",
    )
    m2.metric(
        "Frequency (orders)",
        f"{int(frequency)}",
        delta=f"{prediction['delta_frequency']:+.2f} vs segment avg ({prediction['avg_frequency']:.2f})",
        border=True,
        height="stretch",
    )
    m3.metric(
        "Monetary spend",
        f"£{monetary:,.2f}",
        delta=f"£{prediction['delta_monetary']:+,.2f} vs segment avg (£{prediction['avg_monetary']:,.2f})",
        border=True,
        height="stretch",
    )

    st.space("small")
    with st.container(border=True, key="highlight_seg_benchmark"):
        st.markdown("**All cluster benchmarks**")
        st.caption("Reference RFM centroids across all four K-Means clusters.")
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "£%,.2f"},
                "grid": {"left": "6%", "right": "6%", "top": "12%", "bottom": "14%", "containLabel": True},
                "dataset": {"source": profile_df[["Segment", "Avg monetary (£)"]]},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value"},
                "series": [
                    {
                        "type": "bar",
                        "name": "Avg monetary (£)",
                        "barMaxWidth": 52,
                        "encode": {"x": "Segment", "y": "Avg monetary (£)"},
                    }
                ],
            },
            height=270,
            alt="Bar chart comparing average monetary spend across High-Value, Regular, Occasional, and At-Risk clusters.",
        )

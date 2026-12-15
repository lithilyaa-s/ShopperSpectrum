import streamlit as st

from components.header import render_header
from utils.models import load_cluster_profiles, load_platform_summary

render_header(
    title="Shopper Spectrum",
    subtitle="Customer segmentation and item-based product intelligence for e-commerce",
    badge_label="Retail ML Platform",
)

summary = load_platform_summary()

st.subheader("Platform snapshot", icon=":material/monitoring:")
with st.grid(4):
    st.metric(
        "Customers analyzed",
        f"{summary['customers']:,}",
        border=True,
        height="stretch",
    )
    st.metric(
        "Catalog products",
        f"{summary['products']:,}",
        border=True,
        height="stretch",
    )
    st.metric(
        "Gross revenue",
        f"£{summary['revenue'] / 1_000_000:.2f}M",
        border=True,
        height="stretch",
    )
    st.metric(
        "RFM segments",
        str(summary["clusters"]),
        border=True,
        height="stretch",
    )

st.space("small")
st.subheader("Intelligence modules", icon=":material/hub:")

left_col, right_col = st.columns(2)

with left_col:
    with st.container(border=True, height="stretch", key="highlight_rec_overview"):
        st.markdown("### Product recommendation engine")
        st.caption("Item-based collaborative filtering · Cosine similarity")
        st.write(
            "Discover the top 5 co-purchased products for any catalog item using a "
            "customer-by-product purchase matrix across 3,877 distinct products."
        )
        with st.container(horizontal=True):
            st.badge("Cosine similarity", icon=":material/compare_arrows:", color="gray")
            st.badge("Top-5 matching", icon=":material/auto_awesome:", color="gray")
        st.space("stretch")
        if st.button(
            "Open product recommendation",
            icon=":material/arrow_forward:",
            width="stretch",
            key="home_nav_rec",
        ):
            st.switch_page("app_pages/recommendation.py")

with right_col:
    with st.container(border=True, height="stretch", key="highlight_seg_overview"):
        st.markdown("### Customer segmentation predictor")
        st.caption("RFM feature engineering · K-Means clustering (k = 4)")
        st.write(
            "Classify any shopper into High-Value, Regular, Occasional, or At-Risk "
            "segments from Recency, Frequency, and Monetary metrics in real time."
        )
        with st.container(horizontal=True):
            st.badge("StandardScaler", icon=":material/tune:", color="gray")
            st.badge("4 RFM tiers", icon=":material/groups:", color="gray")
        st.space("stretch")
        if st.button(
            "Open customer segmentation",
            icon=":material/arrow_forward:",
            width="stretch",
            key="home_nav_seg",
        ):
            st.switch_page("app_pages/segmentation.py")

st.space("small")
st.subheader("Customer segment landscape", icon=":material/pie_chart:")

with st.skeleton(height=320):
    _, profile_df = load_cluster_profiles()
    chart_col, table_col = st.columns([1.05, 1.35])

    with chart_col:
        with st.container(border=True, height="stretch", key="highlight_chart_card"):
            st.markdown("**Customer distribution by segment**")
            st.caption("Number of active customers assigned to each RFM cluster.")
            chart_df = profile_df[["Segment", "Customers"]].copy()
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "%,d customers"},
                    "grid": {
                        "left": "8%",
                        "right": "6%",
                        "top": "12%",
                        "bottom": "14%",
                        "containLabel": True,
                    },
                    "dataset": {"source": chart_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Customers",
                            "barMaxWidth": 46,
                            "encode": {"x": "Segment", "y": "Customers"},
                        }
                    ],
                },
                height=300,
                alt=(
                    "Bar chart of customer count across the four RFM segments, led by "
                    "Occasional with 1,414 customers and High-Value with 1,037."
                ),
            )

    with table_col:
        with st.container(border=True, height="stretch", key="highlight_segment_table"):
            st.markdown("**Segment centroid benchmarks**")
            st.caption("Average Recency, Frequency, and Monetary spend per cluster.")
            display_df = profile_df[
                [
                    "Segment",
                    "Customers",
                    "Avg recency (days)",
                    "Avg frequency",
                    "Avg monetary (£)",
                ]
            ]
            st.dataframe(
                display_df,
                hide_index=True,
                width="stretch",
                alt="Summary table of average Recency, Frequency, Monetary spend, and customer count for all four RFM segments.",
                column_config={
                    "Customers": st.column_config.NumberColumn(format="%d"),
                    "Avg recency (days)": st.column_config.NumberColumn(format="%.1f d"),
                    "Avg frequency": st.column_config.NumberColumn(format="%.2f"),
                    "Avg monetary (£)": st.column_config.NumberColumn(format="£%,.2f"),
                },
            )

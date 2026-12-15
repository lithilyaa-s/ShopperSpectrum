import streamlit as st

from components.header import render_header
from utils.models import (
    get_top_recommendations,
    load_product_names,
    load_similarity_matrix,
    resolve_product_name,
)

SAMPLE_PRODUCTS = [
    "GREEN VINTAGE SPOT BEAKER",
    "WHITE HANGING HEART T-LIGHT HOLDER",
    "REGENCY CAKESTAND 3 TIER",
    "JUMBO BAG RED RETROSPOT",
]

render_header(
    title="Product recommendation",
    subtitle="Item-based collaborative filtering powered by cosine similarity",
    badge_label="3,877 catalog items",
)

product_names = load_product_names()

if "rec_active_query" not in st.session_state:
    st.session_state.rec_active_query = None


def _select_sample() -> None:
    picked = st.session_state.get("rec_sample_pill")
    if picked:
        st.session_state["rec_product_input"] = picked
        st.session_state["rec_active_query"] = picked


def _apply_suggestion(product_name: str) -> None:
    st.session_state["rec_product_input"] = product_name
    st.session_state["rec_active_query"] = product_name


with st.container(border=True, key="highlight_rec_input"):
    st.subheader("Search catalog product", icon=":material/search:")
    st.caption(
        "Select a product from the dropdown or type any product name to retrieve the top 5 similar items."
    )

    input_col, btn_col = st.columns([4, 1.3], vertical_alignment="bottom")
    with input_col:
        selected_product = st.selectbox(
            "Product name",
            options=product_names,
            index=None,
            accept_new_options=True,
            placeholder="Select or type a product (e.g. GREEN VINTAGE SPOT BEAKER)",
            key="rec_product_input",
        )
    with btn_col:
        submitted = st.button(
            "Get recommendations",
            type="primary",
            icon=":material/auto_awesome:",
            width="stretch",
            key="btn_get_recs",
        )

    st.pills(
        "Try a sample product",
        options=SAMPLE_PRODUCTS,
        key="rec_sample_pill",
        on_change=_select_sample,
    )

if submitted:
    if not selected_product or not str(selected_product).strip():
        st.warning(
            "Please select or enter a product name before requesting recommendations.",
            icon=":material/warning:",
        )
        st.session_state.rec_active_query = None
    else:
        st.session_state.rec_active_query = str(selected_product)

active_query = st.session_state.get("rec_active_query")

if active_query:
    matched_name, suggestions = resolve_product_name(active_query, product_names)

    if matched_name is None:
        st.warning(
            f"No exact catalog match found for **{active_query.strip()}**.",
            icon=":material/search_off:",
        )
        if suggestions:
            with st.container(border=True, key="highlight_rec_suggestions"):
                st.markdown("**Closest catalog matches**")
                st.caption("Select one of the matching products below to view recommendations:")
                with st.container(horizontal=True):
                    for idx, suggestion in enumerate(suggestions):
                        st.button(
                            suggestion.strip(),
                            key=f"rec_suggest_{idx}",
                            icon=":material/arrow_forward:",
                            on_click=_apply_suggestion,
                            args=(suggestion,),
                        )
    else:
        with st.container(border=True, key="highlight_rec_selected"):
            top_left, top_right = st.columns([3.5, 1.5], vertical_alignment="center")
            with top_left:
                st.caption("SELECTED BASE PRODUCT")
                st.markdown(f"### {matched_name.strip()}")
            with top_right:
                with st.container(horizontal_alignment="right"):
                    st.badge(
                        "Top 5 matches ready",
                        icon=":material/check_circle:",
                        color="green",
                    )

        with st.skeleton(height=320):
            similarity_df = load_similarity_matrix()
            recs_df = get_top_recommendations(matched_name, similarity_df, n=5)

            if recs_df.empty:
                st.error("Unable to compute recommendations for this product.")
            else:
                st.subheader("Recommended similar products", icon=":material/recommend:")

                list_col, chart_col = st.columns([1.25, 1])

                with list_col:
                    for item in recs_df.to_dict("records"):
                        rank = int(item["Rank"])
                        with st.container(
                            border=True,
                            key=f"highlight_rec_item_{rank}",
                        ):
                            r_col, name_col, score_col = st.columns(
                                [0.55, 3.1, 1.35],
                                vertical_alignment="center",
                            )
                            with r_col:
                                st.badge(f"#{rank}", color="gray")
                            with name_col:
                                st.markdown(f"**{item['Product']}**")
                            with score_col:
                                st.caption(f"{item['Match (%)']:.1f}% similarity")
                                st.progress(
                                    min(1.0, max(0.0, float(item["Similarity"])))
                                )

                with chart_col:
                    with st.container(
                        border=True,
                        height="stretch",
                        key="highlight_rec_chart",
                    ):
                        st.markdown("**Cosine similarity profile**")
                        st.caption("Co-purchase similarity score across the top 5 items.")
                        plot_df = recs_df[["Product", "Match (%)"]].iloc[::-1].copy()
                        st.echarts_chart(
                            {
                                "tooltip": {"trigger": "axis", "valueFormatter": "%.1f%%"},
                                "grid": {
                                    "left": "4%",
                                    "right": "8%",
                                    "top": "8%",
                                    "bottom": "10%",
                                    "containLabel": True,
                                },
                                "dataset": {"source": plot_df},
                                "xAxis": {"type": "value", "max": 100},
                                "yAxis": {"type": "category"},
                                "series": [
                                    {
                                        "type": "bar",
                                        "name": "Match (%)",
                                        "barMaxWidth": 26,
                                        "encode": {"x": "Match (%)", "y": "Product"},
                                    }
                                ],
                            },
                            height=340,
                            alt=(
                                f"Horizontal bar chart of top 5 cosine similarity scores for "
                                f"{matched_name.strip()}."
                            ),
                        )

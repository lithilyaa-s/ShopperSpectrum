from pathlib import Path

import streamlit as st

from components.header import inject_highlight_styles

APP_DIR = Path(__file__).resolve().parent
ASSETS_DIR = APP_DIR / "assets"

st.set_page_config(
    page_icon=":material/storefront:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.logo(
    str(ASSETS_DIR / "logo.svg"),
    size="large",
    icon_image=str(ASSETS_DIR / "logo_icon.svg"),
)

inject_highlight_styles()

home_page = st.Page(
    APP_DIR / "app_pages" / "home.py",
    title="Home",
    icon=":material/home:",
    default=True,
    help=(
        "Platform overview with dataset KPIs, module shortcuts, and RFM "
        "segment benchmarks across 4,338 customers."
    ),
)

recommendation_page = st.Page(
    APP_DIR / "app_pages" / "recommendation.py",
    title="Product recommendation",
    icon=":material/recommend:",
    help=(
        "Enter or select any catalog product to find the top 5 co-purchased "
        "recommendations using item-based collaborative filtering."
    ),
)

segmentation_page = st.Page(
    APP_DIR / "app_pages" / "segmentation.py",
    title="Customer segmentation",
    icon=":material/groups:",
    help=(
        "Input Recency, Frequency, and Monetary values to predict a shopper's "
        "K-Means behavioral segment in real time."
    ),
)

navigation = st.navigation(
    {
        "Workspace": [home_page],
        "ML Modules": [recommendation_page, segmentation_page],
    },
    position="sidebar",
)

with st.sidebar:
    st.caption("Online Retail Analytics · 2022–2023")
    st.caption("K-Means (k=4) & Item Cosine Similarity")

navigation.run()

from __future__ import annotations

import streamlit as st

from utils.paths import ASSETS_DIR


def inject_highlight_styles() -> None:
    """Apply subtle off-white & light-grey styling to explicitly keyed highlight boxes."""
    st.html(
        """
        <style>
        .st-key-app_header {
            background: linear-gradient(135deg, #FCFAF6 0%, #EFECE5 100%);
            border: 1px solid #D8D4CA !important;
            border-radius: 14px !important;
            box-shadow: 0 2px 12px rgba(28, 27, 25, 0.04);
        }

        [class*="st-key-highlight_"] {
            background-color: #F4F2EC;
            border: 1px solid #D8D4CA !important;
            border-left: 4px solid #2B2A27 !important;
            border-radius: 12px !important;
            box-shadow: 0 2px 8px rgba(28, 27, 25, 0.03);
        }

        .st-key-highlight_seg_result,
        .st-key-highlight_rec_selected {
            background: linear-gradient(180deg, #FAF8F3 0%, #EFECE4 100%);
            border: 1px solid #CFCAC0 !important;
            border-left: 5px solid #2B2A27 !important;
        }
        </style>
        """
    )


def render_header(title: str, subtitle: str, badge_label: str) -> None:
    """Render the page header featuring the Shopper Spectrum logo and context badge."""
    with st.container(border=True, key="app_header"):
        left_col, right_col = st.columns([4, 2], vertical_alignment="center")
        with left_col:
            brand_row = st.container(horizontal=True, vertical_alignment="center", gap="medium")
            with brand_row:
                st.image(
                    str(ASSETS_DIR / "logo_icon.svg"),
                    width=48,
                    alt="Shopper Spectrum geometric shopping bag and analytics emblem",
                )
                with st.container(gap=None):
                    st.markdown(f"## {title}")
                    st.caption(subtitle)
        with right_col:
            with st.container(horizontal_alignment="right"):
                st.badge(
                    badge_label,
                    icon=":material/verified:",
                    color="gray",
                )

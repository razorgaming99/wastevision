"""WasteVision - Entry Point Aplikasi Streamlit Multi-Halaman.

Menginisialisasi database dan merender halaman yang dipilih pengguna.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# ── Pastikan root project ada di sys.path ─────────────────────
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ── Konfigurasi halaman ───────────────────────────────────────
st.set_page_config(
    page_title="WasteVision",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": "WasteVision - Sistem Deteksi Sampah Berbasis YOLOv8",
    },
)

# ── Inisialisasi database ─────────────────────────────────────
try:
    from database.db import init_db
    init_db()
except Exception as _db_err:
    st.warning(f"⚠️ Database tidak dapat diinisialisasi: {_db_err}")

# ── Custom CSS ────────────────────────────────────────────────
st.markdown(
    """
    <style>
        /* Sembunyikan footer Streamlit default */
        footer {visibility: hidden;}

        /* Header aplikasi */
        .main-header {
            background: linear-gradient(135deg, #2E7D32 0%, #388E3C 100%);
            padding: 1rem 1.5rem;
            border-radius: 0.75rem;
            margin-bottom: 1rem;
            color: white;
        }

        /* Kartu metrik lebih rapi */
        [data-testid="metric-container"] {
            background: #F1F8E9;
            border: 1px solid #C8E6C9;
            border-radius: 0.5rem;
            padding: 0.5rem 0.75rem;
        }

        /* Navigasi sidebar */
        .nav-link {
            display: block;
            padding: 0.5rem 1rem;
            border-radius: 0.4rem;
            margin-bottom: 0.25rem;
            text-decoration: none;
            color: inherit;
            transition: background 0.2s;
        }
        .nav-link:hover {background: #E8F5E9;}

        /* Tombol utama */
        .stButton > button[kind="primary"] {
            background: #2E7D32;
            border: none;
        }
        .stButton > button[kind="primary"]:hover {
            background: #1B5E20;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Sidebar navigasi ──────────────────────────────────────────
with st.sidebar:
    st.markdown(
        """
        <div style='text-align:center; padding: 0.5rem 0 1rem 0;'>
            <span style='font-size:2.5rem;'>♻️</span><br>
            <span style='font-size:1.4rem; font-weight:700; color:#2E7D32;'>WasteVision</span><br>
            <span style='font-size:0.75rem; color:#666;'>Deteksi Sampah • YOLOv8</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    PAGES = {
        "🏠 Dashboard": "dashboard",
        "🔍 Waste Detection": "detection",
        "📜 Detection History": "history",
        "📈 Analytics": "analytics",
        "ℹ️ About": "about",
    }

    if "current_page" not in st.session_state:
        st.session_state["current_page"] = "dashboard"

    for label, key in PAGES.items():
        is_active = st.session_state["current_page"] == key
        btn_type = "primary" if is_active else "secondary"
        if st.button(label, key=f"nav_{key}", use_container_width=True, type=btn_type):
            st.session_state["current_page"] = key
            st.rerun()

    st.divider()
    st.caption("WasteVision MVP v1.0  \nYOLOv8 + Streamlit + SQLite")

# ── Render halaman yang dipilih ───────────────────────────────
page = st.session_state.get("current_page", "dashboard")

try:
    if page == "dashboard":
        from pages.dashboard import render
    elif page == "detection":
        from pages.detection import render
    elif page == "history":
        from pages.history import render
    elif page == "analytics":
        from pages.analytics import render
    elif page == "about":
        from pages.about import render
    else:
        from pages.dashboard import render

    render()

except ImportError as exc:
    st.error(f"⚠️ Halaman tidak dapat dimuat: {exc}")
except Exception as exc:
    st.error(f"⚠️ Terjadi kesalahan: {exc}")
    raise

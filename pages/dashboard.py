"""WasteVision - Halaman Dashboard."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent


def render() -> None:
    st.markdown("## 🏠 Dashboard")
    st.markdown("Ringkasan aktivitas deteksi sampah WasteVision.")

    try:
        from database.db import get_dashboard_stats
        stats = get_dashboard_stats()
    except Exception as e:
        st.error(f"Gagal memuat data dashboard: {e}")
        return

    # ── Metrik utama ──────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🔍 Total Pemeriksaan", stats["total_checks"])
    c2.metric("📦 Total Objek", stats["total_objects"])
    c3.metric("🏆 Kategori Terbanyak", stats["top_class"])
    c4.metric(
        "📊 Rata-rata Confidence",
        f"{stats['avg_conf_overall'] * 100:.1f}%"
        if stats["avg_conf_overall"]
        else "—",
    )

    st.divider()

    col_left, col_right = st.columns([1.2, 1])

    # ── Distribusi kelas ──────────────────────────────────────
    with col_left:
        st.markdown("#### 📊 Distribusi Kategori Sampah")
        dist = stats.get("class_distribution", [])
        if dist:
            df_dist = pd.DataFrame(dist)
            df_dist.columns = ["Kategori", "Jumlah"]
            st.bar_chart(df_dist.set_index("Kategori")["Jumlah"], height=280)
        else:
            st.info("Belum ada data deteksi. Mulai dengan mengunggah gambar di halaman **Waste Detection**.")

    # ── Aktivitas terbaru ─────────────────────────────────────
    with col_right:
        st.markdown("#### 🕐 Aktivitas Terbaru")
        recent = stats.get("recent", [])
        if recent:
            for row in recent:
                with st.container(border=True):
                    st.markdown(
                        f"**{row['filename']}**  \n"
                        f"🗓 {row['created_at']}  \n"
                        f"📦 {row['total_objects']} objek | "
                        f"🎯 {row['avg_confidence'] * 100:.1f}% conf"
                    )
        else:
            st.info("Belum ada riwayat deteksi.")

    # ── Tips ──────────────────────────────────────────────────
    st.divider()
    with st.expander("💡 Panduan Cepat"):
        st.markdown(
            """
            1. **Waste Detection** — Unggah foto sampah, atur threshold, lalu klik deteksi.
            2. **Detection History** — Lihat, ekspor, dan hapus riwayat pemeriksaan.
            3. **Analytics** — Statistik agregat berdasarkan seluruh riwayat.
            4. **About** — Informasi model dan teknologi yang digunakan.
            """
        )

"""WasteVision - Halaman Analytics."""

from __future__ import annotations

import pandas as pd
import streamlit as st


def render() -> None:
    st.markdown("## 📈 Analytics")
    st.markdown(
        "Analisis statistik berdasarkan seluruh riwayat deteksi yang tersimpan di database."
    )

    try:
        from database.db import get_analytics_data
        data = get_analytics_data()
    except Exception as e:
        st.error(f"Gagal memuat data analitik: {e}")
        return

    if data["total"] == 0:
        st.info(
            "📭 Belum ada data untuk dianalisis. "
            "Lakukan beberapa deteksi di halaman **Waste Detection** terlebih dahulu."
        )
        return

    st.metric("📋 Total Pemeriksaan", data["total"])
    st.divider()

    col1, col2 = st.columns(2)

    # ── Distribusi per kelas ──────────────────────────────────
    with col1:
        st.markdown("#### 📊 Total Objek per Kategori")
        per_class = data.get("per_class", [])
        if per_class:
            df_cls = pd.DataFrame(per_class)
            df_cls.columns = ["Kategori", "Total Objek"]
            st.bar_chart(df_cls.set_index("Kategori")["Total Objek"], height=300)

            # Pie-like persentase menggunakan tabel
            total_obj = sum(r["total"] for r in per_class)
            df_pct = df_cls.copy()
            df_pct["Persentase"] = df_pct["Total Objek"].apply(
                lambda x: f"{x / total_obj * 100:.1f}%" if total_obj else "0%"
            )
            st.dataframe(df_pct, use_container_width=True, hide_index=True)
        else:
            st.info("Belum ada data.")

    # ── Rata-rata confidence per kelas ────────────────────────
    with col2:
        st.markdown("#### 🎯 Rata-rata Confidence per Kategori")
        avg_conf = data.get("avg_conf_per_class", [])
        if avg_conf:
            df_conf = pd.DataFrame(avg_conf)
            df_conf.columns = ["Kategori", "Avg Confidence"]
            df_conf["Avg Confidence"] = df_conf["Avg Confidence"].apply(
                lambda x: round(x * 100, 2)
            )
            st.bar_chart(df_conf.set_index("Kategori")["Avg Confidence"], height=300)
            df_conf["Avg Confidence"] = df_conf["Avg Confidence"].apply(
                lambda x: f"{x:.1f}%"
            )
            st.dataframe(df_conf, use_container_width=True, hide_index=True)
        else:
            st.info("Belum ada data.")

    st.divider()

    # ── Aktivitas per hari ────────────────────────────────────
    st.markdown("#### 📅 Aktivitas 30 Hari Terakhir")
    per_day = data.get("per_day", [])
    if per_day:
        df_day = pd.DataFrame(per_day)
        df_day.columns = ["Tanggal", "Pemeriksaan", "Objek Terdeteksi"]
        df_day = df_day.set_index("Tanggal")
        st.line_chart(df_day[["Pemeriksaan", "Objek Terdeteksi"]], height=250)
    else:
        st.info("Tidak ada aktivitas 30 hari terakhir.")

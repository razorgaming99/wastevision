"""WasteVision - Halaman Detection History."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent


def render() -> None:
    st.markdown("## 📜 Detection History")
    st.markdown("Riwayat seluruh pemeriksaan yang telah dilakukan.")

    try:
        from database.db import get_all_history, delete_detection, delete_all_history
    except Exception as e:
        st.error(f"Gagal memuat database: {e}")
        return

    history = get_all_history()

    if not history:
        st.info(
            "📭 Belum ada riwayat deteksi. "
            "Lakukan deteksi pertama di halaman **Waste Detection**."
        )
        return

    # ── Kontrol atas ─────────────────────────────────────────
    col_search, col_date, col_del_all = st.columns([2, 1.5, 1])
    with col_search:
        search_query = st.text_input(
            "🔍 Cari nama file", placeholder="Ketik nama file...", label_visibility="collapsed"
        )
    with col_date:
        date_filter = st.date_input(
            "📅 Filter tanggal",
            value=None,
            label_visibility="collapsed",
            help="Kosongkan untuk menampilkan semua tanggal.",
        )
    with col_del_all:
        if st.button("🗑️ Hapus Semua", type="secondary", use_container_width=True):
            if "confirm_del_all" not in st.session_state:
                st.session_state["confirm_del_all"] = True
            else:
                del st.session_state["confirm_del_all"]

    if st.session_state.get("confirm_del_all"):
        st.warning("⚠️ Yakin ingin menghapus **semua** riwayat? Tindakan ini tidak dapat dibatalkan.")
        c1, c2 = st.columns(2)
        if c1.button("✅ Ya, Hapus Semua", type="primary"):
            cnt = delete_all_history()
            st.success(f"✅ {cnt} riwayat berhasil dihapus.")
            del st.session_state["confirm_del_all"]
            st.rerun()
        if c2.button("❌ Batal"):
            del st.session_state["confirm_del_all"]
            st.rerun()

    # ── Filter ───────────────────────────────────────────────
    if search_query:
        history = [r for r in history if search_query.lower() in r["filename"].lower()]
    if date_filter:
        date_str = date_filter.strftime("%Y-%m-%d")
        history = [r for r in history if str(r["created_at"]).startswith(date_str)]

    if not history:
        st.warning("Tidak ada riwayat yang sesuai dengan pencarian.")
        return

    # ── Tabel ringkasan ───────────────────────────────────────
    st.markdown(f"**{len(history)} riwayat ditemukan**")

    df_history = pd.DataFrame(
        [
            {
                "ID": r["id"],
                "Nama File": r["filename"],
                "Tanggal": r["created_at"],
                "Total Objek": r["total_objects"],
                "Kelas Unik": r["unique_classes"],
                "Avg Confidence": f"{r['avg_confidence'] * 100:.1f}%",
            }
            for r in history
        ]
    )

    st.dataframe(df_history, use_container_width=True, hide_index=True)

    st.divider()

    # ── Ekspor semua riwayat ──────────────────────────────────
    st.markdown("#### 📥 Ekspor Semua Riwayat")
    exp_col1, exp_col2 = st.columns(2)
    with exp_col1:
        from utils.report import generate_csv_all_history
        csv_data = generate_csv_all_history([dict(r) for r in history])
        st.download_button(
            "⬇️ Unduh CSV (Semua Riwayat)",
            data=csv_data,
            file_name="wastevision_history.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.divider()

    # ── Detail per riwayat ────────────────────────────────────
    st.markdown("#### 🔎 Detail Pemeriksaan")

    # Pilih riwayat
    id_options = [r["id"] for r in history]
    name_map = {r["id"]: f"[#{r['id']}] {r['filename']} — {r['created_at']}" for r in history}
    selected_id = st.selectbox(
        "Pilih riwayat:",
        options=id_options,
        format_func=lambda x: name_map[x],
    )

    if selected_id:
        _show_detail(selected_id)


def _show_detail(detection_id: int) -> None:
    """Tampilkan detail satu riwayat deteksi."""
    from database.db import get_history_by_id, get_details_by_detection, delete_detection
    from utils.image_processing import load_image_from_path
    from utils.report import generate_csv_report, generate_pdf_report

    history_row = get_history_by_id(detection_id)
    if not history_row:
        st.error("Riwayat tidak ditemukan.")
        return

    details = get_details_by_detection(detection_id)
    h = dict(history_row)
    detail_dicts = [dict(d) for d in details]

    with st.container(border=True):
        st.markdown(f"##### 📄 {h['filename']}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("🗓 Tanggal", h["created_at"][:10])
        m2.metric("📦 Total Objek", h["total_objects"])
        m3.metric("🏷️ Kelas Unik", h["unique_classes"])
        m4.metric("🎯 Avg Conf", f"{h['avg_confidence'] * 100:.1f}%")

        # Gambar (jika masih ada)
        result_path = h.get("result_path") or h.get("image_path")
        if result_path:
            img = load_image_from_path(result_path)
            if img:
                col_img, col_data = st.columns([1, 1])
                with col_img:
                    st.markdown("**Gambar Hasil Deteksi**")
                    st.image(img, use_container_width=True)

        # Tabel detail
        if details:
            st.markdown("**Detail Bounding Box**")
            df_detail = pd.DataFrame(
                [
                    {
                        "No": i + 1,
                        "Kelas": d["class_name"],
                        "Confidence": f"{d['confidence'] * 100:.1f}%",
                        "X1": f"{d['x1']:.0f}",
                        "Y1": f"{d['y1']:.0f}",
                        "X2": f"{d['x2']:.0f}",
                        "Y2": f"{d['y2']:.0f}",
                    }
                    for i, d in enumerate(detail_dicts)
                ]
            )
            st.dataframe(df_detail, use_container_width=True, hide_index=True)
        else:
            st.info("Tidak ada objek terdeteksi pada pemeriksaan ini.")

        # ── Ekspor ───────────────────────────────────────────
        st.markdown("**Ekspor Laporan**")
        ec1, ec2, ec3 = st.columns(3)

        with ec1:
            csv_data = generate_csv_report(h, detail_dicts)
            st.download_button(
                "📄 Unduh CSV",
                data=csv_data,
                file_name=f"wastevision_report_{detection_id}.csv",
                mime="text/csv",
                use_container_width=True,
            )

        with ec2:
            rp = h.get("result_path")
            pdf_data = generate_pdf_report(h, detail_dicts, rp)
            st.download_button(
                "📑 Unduh PDF",
                data=pdf_data,
                file_name=f"wastevision_report_{detection_id}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

        with ec3:
            # Hapus riwayat ini
            if st.button(
                "🗑️ Hapus Riwayat Ini",
                type="secondary",
                use_container_width=True,
                key=f"del_{detection_id}",
            ):
                st.session_state[f"confirm_del_{detection_id}"] = True

        if st.session_state.get(f"confirm_del_{detection_id}"):
            st.warning("⚠️ Yakin ingin menghapus riwayat ini?")
            cc1, cc2 = st.columns(2)
            if cc1.button("✅ Ya, Hapus", type="primary", key=f"yes_del_{detection_id}"):
                delete_detection(detection_id)
                st.success("✅ Riwayat berhasil dihapus.")
                for key in [f"confirm_del_{detection_id}"]:
                    if key in st.session_state:
                        del st.session_state[key]
                st.rerun()
            if cc2.button("❌ Batal", key=f"no_del_{detection_id}"):
                del st.session_state[f"confirm_del_{detection_id}"]
                st.rerun()

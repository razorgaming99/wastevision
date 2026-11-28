"""WasteVision - Halaman Waste Detection."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best.pt"


@st.cache_resource(show_spinner="⏳ Memuat model YOLOv8...")
def _load_detector(model_path: str):
    from utils.detector import WasteDetector
    return WasteDetector(model_path)


def render() -> None:
    st.markdown("## 🔍 Waste Detection")
    st.markdown(
        "Unggah foto lingkungan, atur parameter deteksi, lalu analisis kandungan sampah."
    )

    # ── Muat model ───────────────────────────────────────────
    detector = None
    try:
        detector = _load_detector(str(MODEL_PATH))
    except FileNotFoundError:
        st.error(
            "⚠️ Model belum tersedia. Jalankan `python train.py` atau letakkan "
            "`best.pt` di folder `models/`."
        )
        return
    except Exception as exc:
        st.error(f"⚠️ Gagal memuat model: {exc}")
        return

    # ── Sidebar parameter ────────────────────────────────────
    with st.sidebar:
        st.markdown("### ⚙️ Parameter Deteksi")
        conf_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.25,
            step=0.05,
            help="Semakin tinggi → lebih sedikit tapi lebih yakin.",
        )
        iou_threshold = st.slider(
            "IoU Threshold (NMS)",
            min_value=0.1,
            max_value=0.9,
            value=0.45,
            step=0.05,
            help="Ambang tumpang tindih bounding box.",
        )
        imgsz = st.select_slider(
            "Image Size",
            options=[320, 416, 640, 800, 1280],
            value=640,
            help="Ukuran inferensi model. Lebih besar = lebih akurat, lebih lambat.",
        )
        st.divider()
        st.markdown("### 🏷️ Kelas Terdeteksi")
        for idx, name in detector.class_names.items():
            emoji_map = {
                "CARDBOARD": "📦",
                "GLASS": "🫙",
                "METAL": "⚙️",
                "PAPER": "📄",
                "PLASTIC": "🧴",
                "LITTER": "🗑️",
            }
            emoji = emoji_map.get(name, "•")
            st.markdown(f"{emoji} `{idx}` {name}")

    # ── Upload gambar ────────────────────────────────────────
    uploaded = st.file_uploader(
        "📁 Unggah Gambar (JPG, JPEG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        help=f"Ukuran file maksimum 20 MB.",
    )

    if uploaded is None:
        st.info("👆 Unggah gambar untuk memulai deteksi.")
        _show_placeholder()
        return

    # Validasi
    from utils.image_processing import validate_image_file, save_uploaded_image, save_result_image
    is_valid, err_msg = validate_image_file(uploaded)
    if not is_valid:
        st.error(f"⚠️ {err_msg}")
        return

    # Buka gambar
    try:
        from utils.detector import preprocess_image
        image = preprocess_image(uploaded.getvalue())
    except Exception:
        st.error("⚠️ File gambar tidak dapat dibaca. Coba unggah file JPG/PNG lain.")
        return

    # ── Tombol deteksi ───────────────────────────────────────
    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        run_btn = st.button("🚀 Deteksi Sekarang", type="primary", use_container_width=True)

    if not run_btn:
        # Tampilkan preview
        st.markdown("#### 🖼️ Preview Gambar")
        st.image(image, caption=uploaded.name, use_container_width=True)
        return

    # ── Jalankan deteksi ─────────────────────────────────────
    with st.spinner("🔍 Mendeteksi sampah..."):
        results = detector.detect(image, conf=conf_threshold, iou=iou_threshold, imgsz=imgsz)
        annotated = detector.get_annotated_image(results)
        summary = detector.summarize(results)

    # ── Tampilkan gambar ─────────────────────────────────────
    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("#### 🖼️ Gambar Asli")
        st.image(image, use_container_width=True)
    with col_right:
        st.markdown("#### ✅ Hasil Deteksi")
        st.image(annotated, use_container_width=True)

    # ── Metrik ringkasan ─────────────────────────────────────
    st.divider()
    st.markdown("#### 📊 Ringkasan Hasil Deteksi")

    m1, m2, m3 = st.columns(3)
    m1.metric("📦 Total Objek", summary["total"])
    m2.metric("🏷️ Kelas Unik", summary["unique_classes"])
    m3.metric(
        "🎯 Avg Confidence",
        f"{summary['avg_confidence'] * 100:.1f}%",
    )

    if summary["total"] == 0:
        st.warning(
            "⚠️ Tidak ada objek terdeteksi. Coba turunkan **Confidence Threshold** di sidebar."
        )
    else:
        _show_detection_results(summary, annotated, uploaded.name)
        _save_to_history(
            uploaded_file=uploaded,
            pil_image=image,
            annotated_rgb=annotated,
            summary=summary,
        )


def _show_detection_results(summary: dict, annotated, filename: str) -> None:
    """Tampilkan tabel dan grafik detail hasil deteksi."""
    detections = summary.get("detections", [])

    t_col, c_col = st.columns([1.2, 1])

    with t_col:
        st.markdown("#### 📋 Detail Objek Terdeteksi")
        if detections:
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
                    for i, d in enumerate(detections)
                ]
            )
            st.dataframe(df_detail, use_container_width=True, hide_index=True)

    with c_col:
        st.markdown("#### 📊 Distribusi Kategori")
        per_class = summary["per_class"]
        total = sum(per_class.values())
        df_dist = pd.DataFrame(
            [
                {
                    "Kategori": k,
                    "Jumlah": v,
                    "Persentase": f"{v / total * 100:.1f}%",
                }
                for k, v in per_class.items()
            ]
        )
        st.dataframe(df_dist, use_container_width=True, hide_index=True)
        st.bar_chart(
            pd.DataFrame(list(per_class.items()), columns=["Kelas", "Jumlah"]).set_index("Kelas"),
            height=200,
        )

    # Unduh gambar hasil
    st.divider()
    import io
    buf = io.BytesIO()
    from PIL import Image as _PIL
    _PIL.fromarray(annotated).save(buf, format="JPEG", quality=90)
    st.download_button(
        "⬇️ Unduh Gambar Hasil Deteksi",
        data=buf.getvalue(),
        file_name=f"result_{filename}",
        mime="image/jpeg",
    )


def _save_to_history(uploaded_file, pil_image, annotated_rgb, summary: dict) -> None:
    """Simpan hasil deteksi ke database dan storage."""
    try:
        from utils.image_processing import save_uploaded_image, save_result_image
        from database.db import save_detection

        img_path = save_uploaded_image(uploaded_file, pil_image)
        result_path = save_result_image(annotated_rgb, uploaded_file.name)

        save_detection(
            filename=uploaded_file.name,
            total_objects=summary["total"],
            unique_classes=summary["unique_classes"],
            avg_confidence=summary["avg_confidence"],
            detections=summary.get("detections", []),
            image_path=img_path,
            result_path=result_path,
        )
        st.success("✅ Hasil deteksi berhasil disimpan ke riwayat.")
    except Exception as e:
        st.warning(f"⚠️ Hasil tidak tersimpan ke riwayat: {e}")


def _show_placeholder() -> None:
    """Tampilkan placeholder saat belum ada gambar."""
    st.markdown("---")
    cols = st.columns(3)
    items = [
        ("📦", "CARDBOARD", "Kardus dan karton"),
        ("🫙", "GLASS", "Botol dan kaca"),
        ("⚙️", "METAL", "Kaleng dan logam"),
        ("📄", "PAPER", "Kertas dan koran"),
        ("🧴", "PLASTIC", "Botol plastik"),
        ("🗑️", "LITTER", "Sampah liar umum"),
    ]
    for i, (emoji, name, desc) in enumerate(items):
        with cols[i % 3]:
            st.info(f"{emoji} **{name}**  \n{desc}")

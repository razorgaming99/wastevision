"""WasteVision - Halaman About / Model Information."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best.pt"


def render() -> None:
    st.markdown("## ℹ️ About & Model Information")

    # ── Deskripsi Aplikasi ────────────────────────────────────
    st.markdown(
        """
        **WasteVision** adalah aplikasi web *Computer Vision* yang mampu mendeteksi
        dan mengklasifikasikan sampah secara otomatis dari foto menggunakan model
        deep learning **YOLOv8** (You Only Look Once versi 8).

        Aplikasi ini dikembangkan sebagai proyek akademik untuk mendukung
        kesadaran lingkungan dan pengelolaan sampah berbasis teknologi.
        """
    )

    st.divider()

    # ── Informasi Model ───────────────────────────────────────
    st.markdown("### 🤖 Informasi Model")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Detail Model**")
        if MODEL_PATH.is_file():
            try:
                from utils.detector import WasteDetector
                # Muat tanpa cache untuk halaman ini
                detector = WasteDetector(str(MODEL_PATH))
                info = detector.get_model_info()

                size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)

                st.markdown(
                    f"""
                    | Atribut | Nilai |
                    |---|---|
                    | **File Model** | `{info['model_file']}` |
                    | **Framework** | Ultralytics YOLOv8 |
                    | **Task** | {info['task']} |
                    | **Jumlah Kelas** | {info['num_classes']} |
                    | **Ukuran File** | {size_mb:.1f} MB |
                    """
                )
            except Exception as e:
                st.warning(f"Model ditemukan tapi tidak dapat dimuat: {e}")
                st.markdown(f"**File:** `{MODEL_PATH.name}`")
        else:
            st.warning("Model `best.pt` belum tersedia.")

    with col2:
        st.markdown("**Kategori Sampah yang Dideteksi**")
        desc_map = {
            "CARDBOARD": ("📦", "Kardus, karton, kemasan kertas tebal"),
            "GLASS": ("🫙", "Botol kaca, pecahan kaca, wadah kaca"),
            "METAL": ("⚙️", "Kaleng aluminium, besi, logam"),
            "PAPER": ("📄", "Kertas, koran, majalah, tisu"),
            "PLASTIC": ("🧴", "Botol plastik, kantong plastik, wadah plastik"),
            "LITTER": ("🗑️", "Sampah liar campuran, sampah umum"),
        }
        active_classes = (
            info["class_names"]
            if MODEL_PATH.is_file() and "info" in locals()
            else {0: "LITTER", 1: "CARDBOARD", 2: "GLASS", 3: "METAL", 4: "PAPER", 5: "PLASTIC"}
        )
        for cid, name in sorted(active_classes.items()):
            emoji, desc = desc_map.get(name, ("•", "Kategori sampah"))
            st.markdown(f"**{emoji} {name}** (ID: `{cid}`)  \n{desc}")

    st.divider()

    # ── Teknologi ─────────────────────────────────────────────
    st.markdown("### 🛠️ Teknologi yang Digunakan")
    tech_cols = st.columns(3)
    techs = [
        ("🐍 Python", "Bahasa pemrograman utama"),
        ("🌊 Streamlit", "Framework UI web interaktif"),
        ("🔍 YOLOv8", "Model deteksi objek real-time"),
        ("🔥 PyTorch", "Deep learning framework"),
        ("📸 OpenCV", "Pemrosesan gambar"),
        ("🗄️ SQLite", "Database lokal ringan"),
        ("📊 Pandas", "Analisis data tabular"),
        ("🖼️ Pillow", "Manipulasi gambar"),
        ("📑 fpdf2", "Generasi laporan PDF"),
    ]
    for i, (name, desc) in enumerate(techs):
        with tech_cols[i % 3]:
            st.info(f"**{name}**  \n{desc}")

    st.divider()

    # ── Informasi Dataset ─────────────────────────────────────
    st.markdown("### 📦 Dataset")
    st.markdown(
        """
        **Sumber:** [Garbage Detection Dataset - Kaggle](https://www.kaggle.com/datasets/pravesh212006/garbage-detection-dataset)

        Dataset adalah gabungan dua sumber:
        - **`garb_*`** — Foto per material (cardboard, glass, metal, paper, plastic, trash)
        - **`litter_*`** — Foto sampah liar di lingkungan dengan anotasi asli

        | ID | Kelas | Asal Data |
        |---|---|---|
        | 0 | CARDBOARD | `garb_*cardboard*` |
        | 1 | GLASS | `garb_*glass*` |
        | 2 | METAL | `garb_*metal*` |
        | 3 | PAPER | `garb_*paper*` |
        | 4 | PLASTIC | `garb_*plastic*` |
        | 5 | LITTER | `garb_*trash*` + seluruh `litter_*` |
        """
    )

    st.divider()

    # ── Keterbatasan Model ────────────────────────────────────
    st.markdown("### ⚠️ Keterbatasan Model")
    st.warning(
        """
        **Hal yang perlu diperhatikan:**
        - Bounding box untuk kelas material (`CARDBOARD`, `GLASS`, dll.) dari dataset `garb_*`
          cenderung menutupi seluruh gambar karena anotasi aslinya memang demikian.
        - Bounding box untuk `LITTER` biasanya lebih presisi karena berasal dari anotasi asli.
        - Model belum dilatih untuk mendeteksi sampah organik/biodegradable.
        - Performa bisa menurun pada gambar dengan pencahayaan sangat rendah atau sudut ekstrem.
        - Inferensi berjalan pada CPU, sehingga mungkin lebih lambat dibanding GPU.
        """
    )

    st.divider()

    # ── Evaluasi Model ────────────────────────────────────────
    st.markdown("### 📏 Evaluasi Model")
    st.info(
        """
        Untuk mengevaluasi model, jalankan:
        ```bash
        python utils/check_model.py
        ```

        Script ini menjalankan model pada gambar uji dan menampilkan:
        - Akurasi top-1 per kelas
        - Sebaran prediksi (apakah model membedakan kelas dengan baik)

        **Catatan:** Dataset test harus tersedia di `dataset/wastevision_data/images/test/`
        """
    )

    st.divider()

    # ── Cara Penggunaan ───────────────────────────────────────
    st.markdown("### 🚀 Cara Menjalankan Aplikasi")
    st.code(
        """# 1. Buat virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\\Scripts\\activate

# 2. Install dependensi
pip install -r requirements.txt

# 3. Jalankan aplikasi
streamlit run app.py
""",
        language="bash",
    )

    st.divider()
    st.caption("WasteVision • YOLOv8 + Streamlit • Proyek Computer Vision Akademik")

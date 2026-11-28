# ♻️ WasteVision: Sistem Deteksi Sampah Berbasis YOLOv8

WasteVision adalah aplikasi web **Computer Vision** yang mendeteksi dan mengklasifikasikan
sampah secara otomatis dari foto menggunakan **YOLOv8** (Ultralytics) dengan antarmuka
**Streamlit** yang modern dan interaktif.

---

## 🎯 Fitur Utama

| Fitur | Keterangan |
|---|---|
| 🔍 **Deteksi Otomatis** | Upload foto → deteksi langsung dengan bounding box |
| 🏷️ **6 Kategori Sampah** | CARDBOARD, GLASS, METAL, PAPER, PLASTIC, LITTER |
| 📊 **Statistik Real-time** | Total objek, kelas unik, rata-rata confidence |
| 📜 **Riwayat Deteksi** | Tersimpan di SQLite, dapat dicari dan difilter |
| 📥 **Ekspor Laporan** | Unduh laporan CSV atau PDF per pemeriksaan |
| 📈 **Analytics Dashboard** | Statistik agregat seluruh riwayat |
| ⚙️ **Konfigurasi Threshold** | Atur confidence, IoU, dan ukuran gambar |
| 🖼️ **Multi-format** | Mendukung JPG, JPEG, PNG, WEBP |

---

## 📁 Struktur Project

```
wastevision/
├── app.py                      # Entry point Streamlit (multi-halaman)
├── train.py                    # Script training YOLOv8
├── requirements.txt            # Dependensi Python
├── packages.txt                # Dependensi sistem (Streamlit Cloud)
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml             # Tema dan konfigurasi Streamlit
├── data/
│   └── data.yaml               # Konfigurasi dataset YOLO (6 kelas)
├── database/
│   └── db.py                   # SQLite: inisialisasi, CRUD, statistik
├── models/
│   └── best.pt                 # Model YOLOv8 hasil training
├── pages/
│   ├── dashboard.py            # Halaman Dashboard
│   ├── detection.py            # Halaman Waste Detection
│   ├── history.py              # Halaman Detection History
│   ├── analytics.py            # Halaman Analytics
│   └── about.py                # Halaman About & Model Info
├── utils/
│   ├── detector.py             # WasteDetector: wrapper YOLOv8
│   ├── image_processing.py     # Preprocessing & penyimpanan gambar
│   ├── report.py               # Generator laporan CSV & PDF
│   ├── check_model.py          # Uji kualitas model per kelas
│   └── relabel_dataset.py      # Konversi label dataset Kaggle → 6 kelas
├── storage/
│   ├── uploads/                # Gambar yang diunggah (auto-created)
│   ├── results/                # Gambar hasil anotasi (auto-created)
│   └── wastevision.db          # Database SQLite (auto-created)
├── tests/
│   └── test_wastevision.py     # Test suite lengkap (pytest)
├── assets/                     # Screenshot & aset statis
└── dataset/                    # Dataset (tidak di-commit ke git)
```

---

## 📦 Dataset

**Sumber:** [Garbage Detection Dataset - Kaggle](https://www.kaggle.com/datasets/pravesh212006/garbage-detection-dataset)

Dataset adalah gabungan dua sumber yang label aslinya semua berkelas `0`:

| ID | Kelas | Asal Data |
|---|---|---|
| 0 | CARDBOARD | `garb_*cardboard*` |
| 1 | GLASS | `garb_*glass*` |
| 2 | METAL | `garb_*metal*` |
| 3 | PAPER | `garb_*paper*` |
| 4 | PLASTIC | `garb_*plastic*` |
| 5 | LITTER | `garb_*trash*` + seluruh `litter_*` |

**Langkah menyiapkan dataset:**
```bash
# 1. Letakkan folder merged_dataset dari Kaggle ke:
#    dataset/merged_dataset/images/ dan dataset/merged_dataset/labels/

# 2. Relabel dataset (sekali saja)
python utils/relabel_dataset.py

# 3. Siap training
python train.py
```

> **Keterbatasan:** Bounding box kelas material (`garb_*`) mencakup seluruh gambar
> karena anotasi asli dataset demikian. Bounding box LITTER lebih presisi karena
> berasal dari anotasi asli `litter_*`.

---

## 🔧 Persyaratan Sistem

| Komponen | Minimum |
|---|---|
| **Python** | 3.10 atau lebih baru |
| **RAM** | 2 GB (inferensi CPU) |
| **Disk** | 2 GB (model + dependensi) |
| **OS** | Linux, macOS, atau Windows |
| **GPU** | Opsional (inferensi lebih cepat) |

---

## 🚀 Instalasi

```bash
# 1. Clone atau masuk ke folder project
cd wastevision/

# 2. Buat virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependensi
pip install -r requirements.txt
```

---

## ▶️ Menjalankan Aplikasi

```bash
streamlit run app.py
```

Buka `http://localhost:8501` di browser.

---

## 🏋️ Training Model

> Lewati langkah ini jika sudah ada `models/best.pt`.

```bash
# Training standar (50 epoch, YOLOv8n)
python train.py

# Training dengan konfigurasi kustom
python train.py --epochs 100 --model yolov8s.pt --imgsz 640 --batch 8
```

| Argumen | Default | Keterangan |
|---|---|---|
| `--epochs` | 50 | Jumlah epoch |
| `--model` | `yolov8n.pt` | Bobot awal YOLOv8 |
| `--imgsz` | 640 | Ukuran gambar input |
| `--batch` | 16 | Batch size |
| `--data` | `data/data.yaml` | Konfigurasi dataset |

Setelah selesai, `best.pt` otomatis disalin ke `models/best.pt`.

💡 **Tips:** Tidak punya GPU? Jalankan `train.py` di Google Colab/Kaggle Notebook
(aktifkan GPU), lalu unduh `best.pt` dan letakkan di folder `models/`.

---

## 📱 Cara Menggunakan Aplikasi

1. **Dashboard** — Lihat ringkasan statistik dan aktivitas terbaru.
2. **Waste Detection** — Unggah gambar (JPG/PNG/WEBP), atur threshold, klik **Deteksi**.
3. **Detection History** — Lihat, cari, ekspor (CSV/PDF), atau hapus riwayat.
4. **Analytics** — Statistik distribusi kelas dan tren aktivitas.
5. **About** — Informasi model, teknologi, dan panduan evaluasi.

---

## 🧪 Menjalankan Pengujian

```bash
# Install pytest jika belum ada
pip install pytest

# Jalankan seluruh test
pytest tests/ -v

# Jalankan dengan coverage
pip install pytest-cov
pytest tests/ -v --cov=. --cov-report=term-missing
```

Test yang tersedia (11 kategori):
- ✅ Model berhasil dimuat dan memiliki 6 kelas
- ✅ Gambar valid berhasil diproses
- ✅ Gambar tidak valid ditangani dengan error yang jelas
- ✅ Hasil deteksi kosong ditangani
- ✅ Ringkasan konsisten dengan bounding box
- ✅ Database menyimpan dan menghapus riwayat dengan benar
- ✅ Tidak ada SQL injection
- ✅ CSV dan PDF berhasil digenerate
- ✅ Semua halaman dapat di-import tanpa error

---

## 🔎 Evaluasi Kualitas Model

```bash
# Evaluasi model pada dataset test
python utils/check_model.py

# Dengan opsi kustom
python utils/check_model.py --model models/best.pt --images dataset/wastevision_data/images/test --n 40 --conf 0.25
```

Output menampilkan akurasi top-1 per kelas dan distribusi prediksi.

**Metrik training** (dari `runs/wastevision*/results.csv`):
- Precision, Recall, mAP50, mAP50-95

> Dataset test harus tersedia di `dataset/wastevision_data/images/test/`.
> Tanpa dataset, evaluasi tidak dapat dijalankan dan hasil tidak dapat disimulasikan.

---

## 🛠️ Pemecahan Masalah

| Masalah | Solusi |
|---|---|
| "Model belum tersedia" | Jalankan `python train.py` atau letakkan `best.pt` di `models/` |
| Training meminta dataset | Jalankan `python utils/relabel_dataset.py` terlebih dahulu |
| Aplikasi salah menampilkan kelas | Hapus model lama dan latih ulang |
| `libGL.so.1` error saat deploy | Pastikan `packages.txt` ada dan berisi `libgl1` |
| Memori habis saat training | Kecilkan `--batch` (coba 8 atau 4) |
| PDF tidak terbuka | Pastikan `fpdf2` terinstall: `pip install fpdf2` |
| Gambar tidak bisa dibuka | Format didukung: JPG, JPEG, PNG, WEBP (maks. 20 MB) |

---

## 📚 Teknologi

| Teknologi | Peran |
|---|---|
| **Python 3.10+** | Bahasa pemrograman |
| **Streamlit ≥1.40** | UI framework web interaktif |
| **Ultralytics YOLOv8** | Model deteksi objek |
| **PyTorch** | Deep learning framework |
| **OpenCV** | Pemrosesan gambar |
| **Pillow** | Manipulasi gambar |
| **NumPy / Pandas** | Komputasi numerik & data |
| **SQLite** | Database lokal ringan |
| **fpdf2** | Generasi laporan PDF |

---

## ☁️ Deploy ke Streamlit Community Cloud

1. Push project ke GitHub (pastikan `models/best.pt` ikut):
   ```bash
   git add .
   git commit -m "WasteVision MVP"
   git push origin main
   ```
2. Buka [share.streamlit.io](https://share.streamlit.io) → **Create app**
3. Pilih repo, branch `main`, Main file: `app.py`
4. Advanced settings → Python **3.11**
5. Deploy

> `requirements.txt` menggunakan PyTorch CPU agar instalasi ringan.
> `packages.txt` menyertakan `libgl1` untuk OpenCV.

---

## ⚠️ Keterbatasan Model

- Bounding box kelas material cenderung besar (seluruh gambar) karena anotasi dataset demikian
- Belum mendukung deteksi sampah organik/biodegradable
- Performa menurun pada gambar gelap atau sudut ekstrem
- Inferensi CPU lebih lambat dibanding GPU
- Kelas `LITTER` mencakup sampah umum yang tidak termasuk 5 kategori lainnya

---

## 📄 Lisensi & Kredit

Dataset © pemilik dataset di Kaggle. Proyek ini dibuat untuk keperluan akademik.

WasteVision MVP v1.0 • YOLOv8 + Streamlit + SQLite

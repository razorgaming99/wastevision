"""WasteVision - Test Suite.

Menguji komponen utama: model, database, image processing, dan report.
Jalankan dengan: pytest tests/ -v
"""

from __future__ import annotations

import io
import sqlite3
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

# ── Setup path ────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODEL_PATH = ROOT / "models" / "best.pt"


# ══════════════════════════════════════════════════════════════
# FIXTURES
# ══════════════════════════════════════════════════════════════


@pytest.fixture
def sample_rgb_image() -> Image.Image:
    """Gambar RGB sederhana 100x100 piksel berisi noise acak."""
    arr = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    return Image.fromarray(arr, "RGB")


@pytest.fixture
def sample_large_image() -> Image.Image:
    """Gambar berukuran besar (3000x2000) untuk uji resize."""
    arr = np.random.randint(0, 255, (2000, 3000, 3), dtype=np.uint8)
    return Image.fromarray(arr, "RGB")


@pytest.fixture
def temp_db(tmp_path):
    """Database SQLite sementara untuk pengujian isolasi."""
    import database.db as db_module

    orig_path = db_module.DB_PATH
    db_module.DB_PATH = tmp_path / "test.db"
    db_module.init_db()
    yield db_module
    db_module.DB_PATH = orig_path


@pytest.fixture
def sample_history_id(temp_db):
    """Simpan satu riwayat dummy dan return ID-nya."""
    det_id = temp_db.save_detection(
        filename="test_image.jpg",
        total_objects=3,
        unique_classes=2,
        avg_confidence=0.75,
        detections=[
            {"class_name": "PLASTIC", "confidence": 0.85, "x1": 10, "y1": 20, "x2": 100, "y2": 150},
            {"class_name": "LITTER", "confidence": 0.72, "x1": 200, "y1": 50, "x2": 350, "y2": 300},
            {"class_name": "PLASTIC", "confidence": 0.68, "x1": 400, "y1": 100, "x2": 500, "y2": 250},
        ],
        image_path="/tmp/test_upload.jpg",
        result_path="/tmp/test_result.jpg",
    )
    return det_id


# ══════════════════════════════════════════════════════════════
# TEST 1 & 2: MODEL LOADING
# ══════════════════════════════════════════════════════════════


class TestModelLoading:
    """Uji pemuatan model YOLOv8."""

    @pytest.mark.skipif(not MODEL_PATH.is_file(), reason="Model best.pt tidak ditemukan")
    def test_model_loads_successfully(self):
        """Test 1: Model berhasil dimuat tanpa error."""
        from utils.detector import WasteDetector
        detector = WasteDetector(str(MODEL_PATH))
        assert detector is not None
        assert detector.model is not None

    @pytest.mark.skipif(not MODEL_PATH.is_file(), reason="Model best.pt tidak ditemukan")
    def test_model_has_six_classes(self):
        """Test 2: Model memiliki tepat 6 kelas."""
        from utils.detector import WasteDetector
        detector = WasteDetector(str(MODEL_PATH))
        assert detector.num_classes == 6, (
            f"Diharapkan 6 kelas, model memiliki {detector.num_classes}: {detector.class_names}"
        )

    @pytest.mark.skipif(not MODEL_PATH.is_file(), reason="Model best.pt tidak ditemukan")
    def test_model_class_names(self):
        """Test: Nama kelas sesuai ekspektasi WasteVision."""
        from utils.detector import WasteDetector
        detector = WasteDetector(str(MODEL_PATH))
        expected = {"CARDBOARD", "GLASS", "METAL", "PAPER", "PLASTIC", "LITTER"}
        actual = set(detector.class_names.values())
        assert actual == expected, f"Kelas tidak sesuai. Aktual: {actual}"

    def test_model_not_found_raises(self):
        """Test: FileNotFoundError jika model tidak ada."""
        from utils.detector import WasteDetector
        with pytest.raises(FileNotFoundError):
            WasteDetector("/path/yang/tidak/ada/model.pt")


# ══════════════════════════════════════════════════════════════
# TEST 3 & 4: IMAGE PROCESSING
# ══════════════════════════════════════════════════════════════


class TestImageProcessing:
    """Uji preprocessing gambar."""

    def test_valid_rgb_image_preprocessed(self, sample_rgb_image):
        """Test 3: Gambar valid berhasil diproses."""
        from utils.detector import preprocess_image
        result = preprocess_image(sample_rgb_image)
        assert isinstance(result, Image.Image)
        assert result.mode == "RGB"

    def test_large_image_resized(self, sample_large_image):
        """Test: Gambar besar di-resize agar tidak melebihi MAX_IMAGE_SIZE."""
        from utils.detector import preprocess_image, MAX_IMAGE_SIZE
        result = preprocess_image(sample_large_image)
        assert max(result.size) <= MAX_IMAGE_SIZE

    def test_rgba_image_converted_to_rgb(self):
        """Test: Gambar RGBA dikonversi ke RGB."""
        from utils.detector import preprocess_image
        rgba = Image.new("RGBA", (100, 100), (255, 0, 0, 128))
        result = preprocess_image(rgba)
        assert result.mode == "RGB"

    def test_numpy_array_input(self, sample_rgb_image):
        """Test: numpy array RGB diterima dan diproses."""
        from utils.detector import preprocess_image
        arr = np.array(sample_rgb_image)
        result = preprocess_image(arr)
        assert isinstance(result, Image.Image)
        assert result.mode == "RGB"

    def test_invalid_bytes_raises(self):
        """Test 4: Input bytes tidak valid menghasilkan error yang ditangani."""
        from utils.detector import preprocess_image
        with pytest.raises(Exception):
            # Bytes tidak valid bukan gambar
            preprocess_image(io.BytesIO(b"ini bukan gambar sama sekali"))

    def test_image_validation_allowed_ext(self):
        """Test: Ekstensi yang diizinkan lolos validasi."""
        from utils.image_processing import validate_image_file

        class FakeFile:
            name = "test.jpg"
            def getvalue(self): return b"x" * 100

        is_valid, msg = validate_image_file(FakeFile())
        assert is_valid

    def test_image_validation_disallowed_ext(self):
        """Test: Ekstensi tidak didukung ditolak."""
        from utils.image_processing import validate_image_file

        class FakeFile:
            name = "test.gif"
            def getvalue(self): return b"x" * 100

        is_valid, msg = validate_image_file(FakeFile())
        assert not is_valid
        assert "gif" in msg.lower() or "tidak didukung" in msg.lower()

    def test_image_validation_too_large(self):
        """Test: File melebihi batas ukuran ditolak."""
        from utils.image_processing import validate_image_file, MAX_FILE_SIZE_MB

        class FakeFile:
            name = "big.jpg"
            def getvalue(self): return b"x" * int((MAX_FILE_SIZE_MB + 1) * 1024 * 1024)

        is_valid, msg = validate_image_file(FakeFile())
        assert not is_valid


# ══════════════════════════════════════════════════════════════
# TEST 5: HASIL DETEKSI KOSONG
# ══════════════════════════════════════════════════════════════


class TestEmptyDetection:
    """Uji penanganan hasil deteksi kosong."""

    def test_summarize_empty_results(self):
        """Test 5: summarize mengembalikan nilai default saat tidak ada deteksi."""
        from utils.detector import WasteDetector

        # Mock results object
        class MockBoxes:
            def __len__(self): return 0

        class MockResult:
            boxes = MockBoxes()
            names = {0: "CARDBOARD"}

        class MockResults:
            def __getitem__(self, idx): return MockResult()

        summary = WasteDetector.summarize(MockResults())
        assert summary["total"] == 0
        assert summary["unique_classes"] == 0
        assert summary["per_class"] == {}
        assert summary["avg_confidence"] == 0.0
        assert summary["detections"] == []


# ══════════════════════════════════════════════════════════════
# TEST 6: KONSISTENSI RINGKASAN vs BOUNDING BOX
# ══════════════════════════════════════════════════════════════


class TestSummaryConsistency:
    """Test 6: Ringkasan sesuai dengan bounding box."""

    def test_summary_matches_detections(self):
        """Jumlah di summary harus konsisten dengan list detections."""
        import torch
        from utils.detector import WasteDetector

        class MockBoxes:
            cls = torch.tensor([0, 4, 4, 5], dtype=torch.float32)
            conf = torch.tensor([0.9, 0.8, 0.75, 0.6])
            xyxy = torch.tensor([[10, 20, 100, 150],
                                  [200, 50, 350, 300],
                                  [400, 100, 500, 250],
                                  [50, 300, 200, 400]], dtype=torch.float32)
            def __len__(self): return 4

        class MockResult:
            boxes = MockBoxes()
            names = {0: "CARDBOARD", 4: "PLASTIC", 5: "LITTER"}

        class MockResults:
            def __getitem__(self, idx): return MockResult()

        summary = WasteDetector.summarize(MockResults())
        assert summary["total"] == 4
        assert len(summary["detections"]) == 4
        assert summary["per_class"]["PLASTIC"] == 2
        assert summary["per_class"]["CARDBOARD"] == 1
        assert summary["per_class"]["LITTER"] == 1
        assert summary["unique_classes"] == 3
        assert abs(summary["avg_confidence"] - 0.7625) < 0.001


# ══════════════════════════════════════════════════════════════
# TEST 7, 8, 9: DATABASE
# ══════════════════════════════════════════════════════════════


class TestDatabase:
    """Uji fungsi database SQLite."""

    def test_db_saves_history(self, temp_db):
        """Test 7: Database berhasil menyimpan riwayat."""
        det_id = temp_db.save_detection(
            filename="sampel.jpg",
            total_objects=2,
            unique_classes=2,
            avg_confidence=0.80,
            detections=[],
        )
        assert isinstance(det_id, int)
        assert det_id > 0

    def test_db_saves_details(self, temp_db):
        """Test 8: Detail deteksi tersimpan dengan benar."""
        det_id = temp_db.save_detection(
            filename="sampel.jpg",
            total_objects=1,
            unique_classes=1,
            avg_confidence=0.85,
            detections=[
                {"class_name": "GLASS", "confidence": 0.85, "x1": 10, "y1": 20, "x2": 100, "y2": 150}
            ],
        )
        details = temp_db.get_details_by_detection(det_id)
        assert len(details) == 1
        assert details[0]["class_name"] == "GLASS"
        assert abs(details[0]["confidence"] - 0.85) < 0.001

    def test_db_retrieves_history(self, sample_history_id, temp_db):
        """Test 9a: Riwayat dapat ditampilkan."""
        history = temp_db.get_all_history()
        assert len(history) >= 1
        ids = [r["id"] for r in history]
        assert sample_history_id in ids

    def test_db_deletes_history(self, sample_history_id, temp_db):
        """Test 9b: Riwayat dapat dihapus beserta detail-nya."""
        # Pastikan ada sebelum dihapus
        row = temp_db.get_history_by_id(sample_history_id)
        assert row is not None

        # Hapus
        success = temp_db.delete_detection(sample_history_id)
        assert success

        # Pastikan sudah hilang
        row_after = temp_db.get_history_by_id(sample_history_id)
        assert row_after is None

        # Detail juga harus hilang (cascade)
        details = temp_db.get_details_by_detection(sample_history_id)
        assert len(details) == 0

    def test_db_delete_all(self, sample_history_id, temp_db):
        """Test: Hapus semua riwayat sekaligus."""
        cnt = temp_db.delete_all_history()
        assert cnt >= 1
        history = temp_db.get_all_history()
        assert len(history) == 0

    def test_db_dashboard_stats(self, sample_history_id, temp_db):
        """Test: Dashboard stats mengembalikan data yang masuk akal."""
        stats = temp_db.get_dashboard_stats()
        assert stats["total_checks"] >= 1
        assert stats["total_objects"] >= 0

    def test_db_no_sql_injection(self, temp_db):
        """Test: Input berbahaya tidak merusak database."""
        malicious = "'; DROP TABLE detection_history; --"
        det_id = temp_db.save_detection(
            filename=malicious,
            total_objects=0,
            unique_classes=0,
            avg_confidence=0.0,
            detections=[],
        )
        assert det_id > 0
        # Tabel masih ada
        history = temp_db.get_all_history()
        assert any(r["filename"] == malicious for r in history)


# ══════════════════════════════════════════════════════════════
# TEST 10: EKSPOR CSV DAN PDF
# ══════════════════════════════════════════════════════════════


class TestReportExport:
    """Test 10: CSV dan PDF dapat diekspor."""

    SAMPLE_HISTORY = {
        "id": 1,
        "filename": "sampah.jpg",
        "created_at": "2026-01-01 10:00:00",
        "total_objects": 3,
        "unique_classes": 2,
        "avg_confidence": 0.78,
        "image_path": None,
        "result_path": None,
    }

    SAMPLE_DETAILS = [
        {"class_name": "PLASTIC", "confidence": 0.90, "x1": 10, "y1": 20, "x2": 100, "y2": 150},
        {"class_name": "LITTER", "confidence": 0.75, "x1": 200, "y1": 50, "x2": 350, "y2": 300},
        {"class_name": "PLASTIC", "confidence": 0.68, "x1": 400, "y1": 100, "x2": 500, "y2": 250},
    ]

    def test_csv_report_generation(self):
        """Test 10a: CSV berhasil digenerate dan berisi data yang benar."""
        from utils.report import generate_csv_report
        csv_bytes = generate_csv_report(self.SAMPLE_HISTORY, self.SAMPLE_DETAILS)
        assert isinstance(csv_bytes, bytes)
        assert len(csv_bytes) > 0
        content = csv_bytes.decode("utf-8-sig")
        assert "WasteVision" in content
        assert "sampah.jpg" in content
        assert "PLASTIC" in content
        assert "LITTER" in content

    def test_csv_all_history_generation(self):
        """Test: CSV semua riwayat berhasil digenerate."""
        from utils.report import generate_csv_all_history
        history_list = [self.SAMPLE_HISTORY, {**self.SAMPLE_HISTORY, "id": 2}]
        csv_bytes = generate_csv_all_history(history_list)
        assert isinstance(csv_bytes, bytes)
        assert len(csv_bytes) > 0

    def test_pdf_report_generation(self):
        """Test 10b: PDF berhasil digenerate."""
        from utils.report import generate_pdf_report
        pdf_bytes = generate_pdf_report(self.SAMPLE_HISTORY, self.SAMPLE_DETAILS)
        assert isinstance(pdf_bytes, bytes)
        assert len(pdf_bytes) > 100
        # PDF dimulai dengan %PDF
        assert pdf_bytes[:4] == b"%PDF"

    def test_pdf_with_empty_details(self):
        """Test: PDF dengan hasil deteksi kosong tidak error."""
        from utils.report import generate_pdf_report
        pdf_bytes = generate_pdf_report(self.SAMPLE_HISTORY, [])
        assert isinstance(pdf_bytes, bytes)
        assert len(pdf_bytes) > 100


# ══════════════════════════════════════════════════════════════
# TEST 11: IMPORT HALAMAN STREAMLIT
# ══════════════════════════════════════════════════════════════


class TestPageImports:
    """Test 11: Semua halaman Streamlit dapat di-import tanpa error."""

    def test_dashboard_imports(self):
        import pages.dashboard
        assert hasattr(pages.dashboard, "render")

    def test_detection_imports(self):
        import pages.detection
        assert hasattr(pages.detection, "render")

    def test_history_imports(self):
        import pages.history
        assert hasattr(pages.history, "render")

    def test_analytics_imports(self):
        import pages.analytics
        assert hasattr(pages.analytics, "render")

    def test_about_imports(self):
        import pages.about
        assert hasattr(pages.about, "render")

    def test_database_module_imports(self):
        import database.db as db
        assert hasattr(db, "init_db")
        assert hasattr(db, "save_detection")
        assert hasattr(db, "get_all_history")
        assert hasattr(db, "delete_detection")

    def test_detector_imports(self):
        from utils.detector import WasteDetector, CLASS_NAMES, preprocess_image
        assert len(CLASS_NAMES) == 6

    def test_report_imports(self):
        from utils.report import generate_csv_report, generate_pdf_report, generate_csv_all_history
        assert callable(generate_csv_report)
        assert callable(generate_pdf_report)

    def test_image_processing_imports(self):
        from utils.image_processing import (
            validate_image_file, save_uploaded_image, save_result_image,
            load_image_from_path, image_to_bytes
        )
        assert callable(validate_image_file)


# ══════════════════════════════════════════════════════════════
# TEST END-TO-END MODEL (opsional, butuh model)
# ══════════════════════════════════════════════════════════════


class TestModelInference:
    """Test model inference end-to-end (hanya jika model tersedia)."""

    @pytest.mark.skipif(not MODEL_PATH.is_file(), reason="Model best.pt tidak ditemukan")
    def test_model_inference_on_random_image(self, sample_rgb_image):
        """Test: Model dapat memproses gambar tanpa crash."""
        from utils.detector import WasteDetector
        detector = WasteDetector(str(MODEL_PATH))
        results = detector.detect(sample_rgb_image, conf=0.25, iou=0.45)
        assert results is not None
        assert len(results) > 0

    @pytest.mark.skipif(not MODEL_PATH.is_file(), reason="Model best.pt tidak ditemukan")
    def test_model_summary_on_random_image(self, sample_rgb_image):
        """Test: summary() mengembalikan struktur data yang benar."""
        from utils.detector import WasteDetector
        detector = WasteDetector(str(MODEL_PATH))
        results = detector.detect(sample_rgb_image, conf=0.1, iou=0.45)
        summary = detector.summarize(results)
        assert "total" in summary
        assert "unique_classes" in summary
        assert "per_class" in summary
        assert "avg_confidence" in summary
        assert "detections" in summary
        assert isinstance(summary["detections"], list)

    @pytest.mark.skipif(not MODEL_PATH.is_file(), reason="Model best.pt tidak ditemukan")
    def test_annotated_image_shape(self, sample_rgb_image):
        """Test: Gambar beranotasi memiliki channel RGB yang benar."""
        from utils.detector import WasteDetector
        detector = WasteDetector(str(MODEL_PATH))
        results = detector.detect(sample_rgb_image)
        annotated = detector.get_annotated_image(results)
        assert annotated.ndim == 3
        assert annotated.shape[2] == 3  # RGB

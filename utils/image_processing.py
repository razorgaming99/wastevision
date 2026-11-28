"""WasteVision - Image processing utilities."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Optional, Tuple
import uuid
from datetime import datetime

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
UPLOAD_DIR = ROOT / "storage" / "uploads"
RESULT_DIR = ROOT / "storage" / "results"

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_FILE_SIZE_MB = 20


def ensure_storage_dirs() -> None:
    """Pastikan direktori penyimpanan ada."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)


def validate_image_file(uploaded_file) -> Tuple[bool, str]:
    """Validasi file yang diunggah.

    Args:
        uploaded_file: Streamlit UploadedFile object.

    Returns:
        (is_valid, error_message)
    """
    if uploaded_file is None:
        return False, "Tidak ada file yang diunggah."

    ext = Path(uploaded_file.name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return False, f"Format tidak didukung: {ext}. Gunakan JPG, JPEG, PNG, atau WEBP."

    # Cek ukuran file
    size_mb = len(uploaded_file.getvalue()) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        return False, f"File terlalu besar ({size_mb:.1f} MB). Maksimum {MAX_FILE_SIZE_MB} MB."

    return True, ""


def save_uploaded_image(uploaded_file, pil_image: Image.Image) -> Optional[str]:
    """Simpan gambar yang diunggah ke direktori uploads.

    Args:
        uploaded_file: Streamlit UploadedFile.
        pil_image: PIL Image yang sudah diproses.

    Returns:
        Path file yang disimpan, atau None jika gagal.
    """
    ensure_storage_dirs()
    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        uid = uuid.uuid4().hex[:8]
        stem = Path(uploaded_file.name).stem[:40]  # batasi panjang nama
        filename = f"{timestamp}_{uid}_{stem}.jpg"
        save_path = UPLOAD_DIR / filename
        pil_image.save(save_path, format="JPEG", quality=90)
        return str(save_path)
    except Exception:
        return None


def save_result_image(annotated_rgb: np.ndarray, original_name: str) -> Optional[str]:
    """Simpan gambar hasil anotasi ke direktori results.

    Args:
        annotated_rgb: numpy array RGB dari detector.
        original_name: nama file asli.

    Returns:
        Path file yang disimpan, atau None jika gagal.
    """
    ensure_storage_dirs()
    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        uid = uuid.uuid4().hex[:8]
        stem = Path(original_name).stem[:40]
        filename = f"result_{timestamp}_{uid}_{stem}.jpg"
        save_path = RESULT_DIR / filename
        result_image = Image.fromarray(annotated_rgb)
        result_image.save(save_path, format="JPEG", quality=90)
        return str(save_path)
    except Exception:
        return None


def load_image_from_path(image_path: str) -> Optional[Image.Image]:
    """Muat gambar dari path, return None jika tidak ada atau rusak."""
    try:
        p = Path(image_path)
        if not p.is_file():
            return None
        return Image.open(p).convert("RGB")
    except Exception:
        return None


def image_to_bytes(pil_image: Image.Image, format: str = "JPEG") -> bytes:
    """Konversi PIL Image ke bytes."""
    buf = io.BytesIO()
    pil_image.save(buf, format=format)
    return buf.getvalue()


def numpy_to_pil(arr: np.ndarray) -> Image.Image:
    """Konversi numpy array RGB ke PIL Image."""
    return Image.fromarray(arr.astype(np.uint8))

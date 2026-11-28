"""WasteVision - Wrapper model YOLOv8 untuk deteksi sampah.

Versi yang diperbaiki:
- Penanganan RGB/BGR yang benar
- EXIF orientation handling
- Preprocessing gambar berukuran besar
- Error handling yang lebih baik
- Mengembalikan detail bounding box lengkap
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
from PIL import Image, ImageOps

# Nama kelas bawaan (urutan sesuai data/data.yaml)
CLASS_NAMES: Dict[int, str] = {
    0: "CARDBOARD",
    1: "GLASS",
    2: "METAL",
    3: "PAPER",
    4: "PLASTIC",
    5: "LITTER",
}

# Warna per kelas untuk bounding box (BGR)
CLASS_COLORS: Dict[int, tuple] = {
    0: (139, 90, 43),    # CARDBOARD - coklat
    1: (0, 200, 200),    # GLASS - cyan
    2: (128, 128, 128),  # METAL - abu-abu
    3: (0, 128, 255),    # PAPER - biru
    4: (0, 200, 0),      # PLASTIC - hijau
    5: (0, 0, 200),      # LITTER - merah
}

MAX_IMAGE_SIZE = 1920  # resize jika lebih besar dari ini

ImageInput = Union[Image.Image, np.ndarray, str, Path]


def preprocess_image(image: ImageInput, max_size: int = MAX_IMAGE_SIZE) -> Image.Image:
    """Konversi berbagai input menjadi PIL Image RGB yang sudah di-preprocess.

    Args:
        image: PIL Image, numpy array (RGB/BGR), path file, atau string path.
        max_size: Ukuran maksimum sisi terpanjang. Gambar lebih besar akan di-resize.

    Returns:
        PIL Image dalam mode RGB, sudah dikoreksi orientasi EXIF.
    """
    if isinstance(image, (str, Path)):
        image = Image.open(image)

    if isinstance(image, np.ndarray):
        # Jika array 3-channel, asumsikan RGB (sudah dikonversi sebelumnya)
        if image.ndim == 3 and image.shape[2] == 3:
            image = Image.fromarray(image.astype(np.uint8), "RGB")
        elif image.ndim == 3 and image.shape[2] == 4:
            image = Image.fromarray(image.astype(np.uint8), "RGBA")
        else:
            image = Image.fromarray(image.astype(np.uint8))

    # Koreksi orientasi EXIF
    image = ImageOps.exif_transpose(image)

    # Konversi ke RGB
    if image.mode != "RGB":
        image = image.convert("RGB")

    # Resize jika terlalu besar (pertahankan aspect ratio)
    w, h = image.size
    if max(w, h) > max_size:
        ratio = max_size / max(w, h)
        new_w, new_h = int(w * ratio), int(h * ratio)
        image = image.resize((new_w, new_h), Image.LANCZOS)

    return image


class WasteDetector:
    """Pembungkus (wrapper) model YOLOv8 hasil training WasteVision."""

    def __init__(self, model_path: Union[str, Path]):
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Model tidak ditemukan di '{self.model_path}'. "
                "Latih model terlebih dahulu dengan `python train.py`, "
                "atau letakkan file best.pt di folder models/."
            )

        from ultralytics import YOLO

        self.model = YOLO(str(self.model_path))
        # Gunakan nama kelas dari model, fallback ke CLASS_NAMES
        raw_names = self.model.names
        self.class_names: Dict[int, str] = {
            int(k): str(v) for k, v in raw_names.items()
        }

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    def detect(
        self,
        image: ImageInput,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
    ):
        """Jalankan deteksi YOLOv8.

        Args:
            image: PIL.Image, path file, atau numpy array berformat RGB.
            conf: ambang confidence (0–1).
            iou: ambang IoU untuk NMS (0–1).
            imgsz: ukuran inferensi model (default: 640).

        Returns:
            List hasil `ultralytics.engine.results.Results`.
        """
        pil_image = preprocess_image(image)

        results = self.model.predict(
            source=pil_image,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            verbose=False,
        )
        return results

    @staticmethod
    def get_annotated_image(results) -> np.ndarray:
        """Kembalikan gambar beranotasi sebagai array numpy RGB."""
        bgr = results[0].plot()
        return bgr[..., ::-1].copy()  # BGR → RGB

    @staticmethod
    def get_detections(results) -> List[Dict[str, Any]]:
        """Ekstrak list deteksi dengan koordinat bounding box.

        Returns:
            List dict dengan kunci:
              - class_name: nama kelas
              - class_id: ID kelas
              - confidence: confidence score (0–1)
              - x1, y1, x2, y2: koordinat bounding box (piksel)
        """
        result = results[0]
        boxes = result.boxes

        if boxes is None or len(boxes) == 0:
            return []

        detections = []
        class_ids = boxes.cls.cpu().numpy().astype(int)
        confidences = boxes.conf.cpu().numpy()
        xyxy = boxes.xyxy.cpu().numpy()
        names = result.names

        for i in range(len(class_ids)):
            cid = int(class_ids[i])
            detections.append(
                {
                    "class_name": names.get(cid, f"class_{cid}"),
                    "class_id": cid,
                    "confidence": float(confidences[i]),
                    "x1": float(xyxy[i][0]),
                    "y1": float(xyxy[i][1]),
                    "x2": float(xyxy[i][2]),
                    "y2": float(xyxy[i][3]),
                }
            )

        return detections

    @staticmethod
    def summarize(results) -> Dict[str, Any]:
        """Ringkas hasil deteksi.

        Returns:
            dict dengan kunci:
              - total: jumlah objek terdeteksi
              - unique_classes: jumlah kelas unik
              - per_class: {nama_kelas: jumlah} (urut dari terbanyak)
              - avg_confidence: rata-rata confidence (0–1)
              - detections: list dict detail per objek
        """
        detections = WasteDetector.get_detections(results)

        if not detections:
            return {
                "total": 0,
                "unique_classes": 0,
                "per_class": {},
                "avg_confidence": 0.0,
                "detections": [],
            }

        counter = Counter(d["class_name"] for d in detections)
        per_class = dict(sorted(counter.items(), key=lambda kv: kv[1], reverse=True))
        avg_conf = float(np.mean([d["confidence"] for d in detections]))

        return {
            "total": len(detections),
            "unique_classes": len(per_class),
            "per_class": per_class,
            "avg_confidence": avg_conf,
            "detections": detections,
        }

    def get_model_info(self) -> Dict[str, Any]:
        """Informasi model untuk ditampilkan di halaman About."""
        return {
            "model_file": self.model_path.name,
            "model_path": str(self.model_path),
            "num_classes": self.num_classes,
            "class_names": self.class_names,
            "task": getattr(self.model, "task", "detect"),
        }

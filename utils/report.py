"""WasteVision - Report generation (CSV dan PDF)."""

from __future__ import annotations

import csv
import io
from datetime import datetime
from typing import Any, Dict, List, Optional


APP_NAME = "WasteVision"
APP_SUBTITLE = "Sistem Deteksi Sampah Berbasis YOLOv8"


# ──────────────────────────── CSV ────────────────────────────


def generate_csv_report(
    history_row: Dict[str, Any],
    details: List[Dict[str, Any]],
) -> bytes:
    """Generate laporan CSV untuk satu hasil deteksi.

    Args:
        history_row: dict dari tabel detection_history.
        details: list dict dari tabel detection_details.

    Returns:
        bytes isi file CSV siap unduh.
    """
    buf = io.StringIO()
    writer = csv.writer(buf)

    # Header aplikasi
    writer.writerow([APP_NAME, APP_SUBTITLE])
    writer.writerow(["Tanggal Pemeriksaan", history_row.get("created_at", "-")])
    writer.writerow(["Nama File", history_row.get("filename", "-")])
    writer.writerow(["Total Objek Terdeteksi", history_row.get("total_objects", 0)])
    writer.writerow(["Jumlah Kelas Unik", history_row.get("unique_classes", 0)])
    writer.writerow(
        [
            "Rata-rata Confidence",
            f"{float(history_row.get('avg_confidence', 0)) * 100:.1f}%",
        ]
    )
    writer.writerow([])

    # Detail bounding box
    writer.writerow(["No.", "Kelas", "Confidence (%)", "X1", "Y1", "X2", "Y2"])
    for idx, d in enumerate(details, start=1):
        writer.writerow(
            [
                idx,
                d.get("class_name", "-"),
                f"{float(d.get('confidence', 0)) * 100:.1f}",
                f"{float(d.get('x1', 0)):.1f}",
                f"{float(d.get('y1', 0)):.1f}",
                f"{float(d.get('x2', 0)):.1f}",
                f"{float(d.get('y2', 0)):.1f}",
            ]
        )

    writer.writerow([])

    # Ringkasan per kelas
    class_counts: Dict[str, int] = {}
    for d in details:
        name = d.get("class_name", "?")
        class_counts[name] = class_counts.get(name, 0) + 1

    writer.writerow(["Ringkasan per Kelas"])
    writer.writerow(["Kelas", "Jumlah", "Persentase"])
    total = sum(class_counts.values())
    for cls, cnt in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
        pct = f"{cnt / total * 100:.1f}%" if total > 0 else "0.0%"
        writer.writerow([cls, cnt, pct])

    return buf.getvalue().encode("utf-8-sig")  # BOM agar Excel terbuka dengan benar


def generate_csv_all_history(
    history_list: List[Dict[str, Any]],
) -> bytes:
    """Generate laporan CSV untuk semua riwayat deteksi.

    Args:
        history_list: list dict dari tabel detection_history.

    Returns:
        bytes isi file CSV.
    """
    buf = io.StringIO()
    writer = csv.writer(buf)

    writer.writerow([APP_NAME, APP_SUBTITLE])
    writer.writerow(["Diekspor pada", datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
    writer.writerow([])

    writer.writerow(
        ["ID", "Nama File", "Tanggal", "Total Objek", "Kelas Unik", "Avg Confidence"]
    )
    for row in history_list:
        writer.writerow(
            [
                row.get("id"),
                row.get("filename"),
                row.get("created_at"),
                row.get("total_objects", 0),
                row.get("unique_classes", 0),
                f"{float(row.get('avg_confidence', 0)) * 100:.1f}%",
            ]
        )

    return buf.getvalue().encode("utf-8-sig")


# ──────────────────────────── PDF ────────────────────────────


def _safe_text(text: Any) -> str:
    """Pastikan teks aman untuk font Helvetica bawaan fpdf2 (latin-1)."""
    return str(text).encode("latin-1", errors="replace").decode("latin-1")


def generate_pdf_report(
    history_row: Dict[str, Any],
    details: List[Dict[str, Any]],
    result_image_path: Optional[str] = None,
) -> bytes:
    """Generate laporan PDF untuk satu hasil deteksi menggunakan fpdf2.

    Args:
        history_row: dict dari tabel detection_history.
        details: list dict dari tabel detection_details.
        result_image_path: path gambar hasil anotasi (opsional).

    Returns:
        bytes isi file PDF siap unduh.
    """
    try:
        from fpdf import FPDF
        from fpdf.enums import XPos, YPos
    except ImportError:
        return _pdf_fallback_csv(history_row, details)

    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # ── Header ──────────────────────────────────────────────
    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(46, 125, 50)  # hijau gelap
    pdf.cell(0, 12, _safe_text(APP_NAME), new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")

    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(80, 80, 80)
    pdf.cell(0, 7, _safe_text(APP_SUBTITLE), new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
    pdf.ln(4)
    pdf.set_draw_color(46, 125, 50)
    pdf.set_line_width(0.8)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(6)

    # ── Informasi Pemeriksaan ───────────────────────────────
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(30, 30, 30)
    pdf.cell(0, 8, "Informasi Pemeriksaan", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(2)

    pdf.set_font("Helvetica", "", 10)
    info_data = [
        ("Tanggal", history_row.get("created_at", "-")),
        ("Nama File", history_row.get("filename", "-")),
        ("Total Objek", str(history_row.get("total_objects", 0))),
        ("Kelas Unik", str(history_row.get("unique_classes", 0))),
        (
            "Rata-rata Confidence",
            f"{float(history_row.get('avg_confidence', 0)) * 100:.1f}%",
        ),
    ]
    for label, value in info_data:
        pdf.set_text_color(100, 100, 100)
        pdf.cell(55, 7, f"{label}:", border=0)
        pdf.set_text_color(30, 30, 30)
        pdf.cell(0, 7, _safe_text(value), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.ln(4)

    # ── Gambar Hasil (jika ada) ─────────────────────────────
    if result_image_path:
        try:
            from pathlib import Path as _P

            if _P(result_image_path).is_file():
                pdf.set_font("Helvetica", "B", 12)
                pdf.set_text_color(30, 30, 30)
                pdf.cell(0, 8, "Hasil Deteksi", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
                pdf.image(result_image_path, x=10, w=190)
                pdf.ln(4)
        except Exception:
            pass

    # ── Detail Bounding Box ─────────────────────────────────
    if details:
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(30, 30, 30)
        pdf.cell(0, 8, "Detail Deteksi", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(2)

        # Header tabel
        pdf.set_fill_color(46, 125, 50)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 9)
        col_w = [10, 32, 25, 25, 25, 25, 25]
        headers = ["No", "Kelas", "Conf (%)", "X1", "Y1", "X2", "Y2"]
        for w, h in zip(col_w, headers):
            pdf.cell(w, 7, h, border=1, fill=True)
        pdf.ln()

        # Baris data
        pdf.set_font("Helvetica", "", 9)
        for idx, d in enumerate(details, 1):
            fill = idx % 2 == 0
            if fill:
                pdf.set_fill_color(240, 248, 240)
            else:
                pdf.set_fill_color(255, 255, 255)
            pdf.set_text_color(30, 30, 30)
            row_vals = [
                str(idx),
                _safe_text(d.get("class_name", "-")),
                f"{float(d.get('confidence', 0)) * 100:.1f}",
                f"{float(d.get('x1', 0)):.0f}",
                f"{float(d.get('y1', 0)):.0f}",
                f"{float(d.get('x2', 0)):.0f}",
                f"{float(d.get('y2', 0)):.0f}",
            ]
            for w, v in zip(col_w, row_vals):
                pdf.cell(w, 6, v, border=1, fill=True)
            pdf.ln()

        pdf.ln(4)

    # ── Ringkasan per Kelas ──────────────────────────────────
    class_counts: Dict[str, int] = {}
    for d in details:
        name = d.get("class_name", "?")
        class_counts[name] = class_counts.get(name, 0) + 1

    if class_counts:
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(30, 30, 30)
        pdf.cell(0, 8, "Ringkasan per Kelas", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(2)

        total = sum(class_counts.values())
        pdf.set_fill_color(46, 125, 50)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 9)
        for w, h in zip([60, 30, 30], ["Kelas", "Jumlah", "Persentase"]):
            pdf.cell(w, 7, h, border=1, fill=True)
        pdf.ln()

        pdf.set_font("Helvetica", "", 9)
        for idx, (cls, cnt) in enumerate(
            sorted(class_counts.items(), key=lambda x: x[1], reverse=True), 1
        ):
            fill = idx % 2 == 0
            if fill:
                pdf.set_fill_color(240, 248, 240)
            else:
                pdf.set_fill_color(255, 255, 255)
            pdf.set_text_color(30, 30, 30)
            pct = f"{cnt / total * 100:.1f}%" if total > 0 else "0.0%"
            for w, v in zip([60, 30, 30], [_safe_text(cls), str(cnt), pct]):
                pdf.cell(w, 6, v, border=1, fill=True)
            pdf.ln()

    # ── Footer ───────────────────────────────────────────────
    pdf.ln(8)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(150, 150, 150)
    pdf.cell(
        0,
        6,
        _safe_text(f"Digenerate oleh {APP_NAME} - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"),
        align="C",
    )

    return bytes(pdf.output())


def _pdf_fallback_csv(
    history_row: Dict[str, Any], details: List[Dict[str, Any]]
) -> bytes:
    """Fallback jika fpdf2 tidak tersedia – kembalikan CSV dalam bytes."""
    return generate_csv_report(history_row, details)

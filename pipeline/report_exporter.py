"""
B2B Lab-Ready Draft Radiology Report Exporter (`pipeline/report_exporter.py`).

Generates inside every run output folder:
  1. `draft_report.html` — Self-contained, print-ready clinical HTML report with:
       - Prominent non-removable safety banner:
         "AI DECISION-SUPPORT DRAFT — FOR QUALIFIED RADIOLOGIST REVIEW & SIGN-OFF ONLY (NOT FOR AUTONOMOUS CLINICAL DIAGNOSIS)"
       - Embedded base64 `key_slices.png` (+ `pathology_key_slices.png` when present)
       - 3-Model Quantitative Metrics Table + optional Pathology Assessment + optional Merlin 3D Screening
       - Alignment & Calibration Status Badges (retired pseudo-probabilistic consensus tiers)
       - Evidence Gate & Numeric Guard Badges (`PASSED` / `QUARANTINED` / `FLAGGED`)
       - Coverage & Assessment Limitations (`UNABLE_TO_ASSESS`) section
       - Inline evidence provenance anchors linking findings directly to CT gallery cards
       - Separated `unverified_vlm_notes` quarantine box
       - Structured Findings, Impression, Discordance Alerts, Uncertainty/Limitations
       - Consultant Radiologist Verification & Signature Block
  2. `draft_report.pdf` — Clean PDF exported via ReportLab (or WeasyPrint if installed),
     with graceful HTML-only fallback recorded transparently if neither PDF engine is installed.
"""

from __future__ import annotations

import base64
import html
import importlib.util
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pipeline.calibration import format_calibrated_confidence_label
from pipeline.lesion_analysis import clean_location_phrase, format_spacing_mm
from pipeline.visualize import orient_slice_radiological, overlay_rl_markers


_LEGACY_TIER_MAP: Dict[str, str] = {
    "FULL_3_MODEL_CONSENSUS": "SPATIAL_MASK_CONCORDANT",
    "PARTIAL_2_MODEL_CONSENSUS": "PARTIAL_MASK_CONCORDANT",
    "HIGH_CONFIDENCE_MULTI_MODEL": "VERIFIED_FINDING",
    "SINGLE_MODEL_FLAG_NEEDS_REVIEW": "INDETERMINATE_NEEDS_REVIEW",
    "FULL_CONSENSUS": "SPATIAL_MASK_CONCORDANT",
}


def sanitize_legacy_tier_label(label: Any) -> str:
    """Replace retired pseudo-probabilistic consensus tier strings with v4.0 verifier/concordance labels."""
    raw = str(label or "INDETERMINATE_NEEDS_REVIEW").strip()
    return _LEGACY_TIER_MAP.get(raw.upper(), raw)


def _anchor_slug(fid: Any) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", str(fid or "")).strip("-") or "finding"


def _safe_float(val: Any, default: float = 0.0) -> float:
    """Safely cast nullable values to float without raising TypeError/ValueError."""
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def reconcile_gallery_finding_ids(
    finding_gallery: Optional[List[Dict[str, Any]]],
    canonical_findings: Optional[Sequence[Dict[str, Any]]],
    id_alias_map: Optional[Dict[str, str]] = None,
    z_tolerance: int = 6,
) -> List[Dict[str, Any]]:
    """
    Remap pre-dedup gallery item `finding_id` values (`pf_01`, `det_cyst_01`, etc.) to their
    canonical deduplicated `finding_id` so HTML `#finding-card-<slug>` anchors match inline
    Evidence Gate badges 1-to-1.
    """
    if not finding_gallery:
        return []
    alias = id_alias_map if isinstance(id_alias_map, dict) else {}
    canon_list = [c for c in (canonical_findings or ()) if isinstance(c, dict)]
    out: List[Dict[str, Any]] = []
    for raw_item in finding_gallery:
        if not isinstance(raw_item, dict):
            continue
        item = dict(raw_item)
        cur_id = str(item.get("finding_id") or "").strip()
        if cur_id and cur_id in alias:
            item["finding_id"] = str(alias[cur_id])
            out.append(item)
            continue
        # Fallback match by (organ hint, peak_z ± z_tolerance)
        g_txt = f"{item.get('finding_name', '')} {item.get('subregion', '')}".lower()
        g_z = item.get("peak_z")
        g_tokens = {w for w in re.findall(r"[a-z]{4,}", g_txt) if w not in {"right", "left", "lobe", "pole", "focal", "simple", "mass", "lesion"}}
        best_fid: Optional[str] = None
        for cf in canon_list:
            cf_fid = str(cf.get("finding_id") or "").strip()
            if not cf_fid:
                continue
            cf_z = cf.get("slice_index")
            z_ok = (g_z is None) or (cf_z is None) or (abs(int(g_z) - int(cf_z)) <= int(z_tolerance))
            if not z_ok:
                continue
            cf_txt = f"{cf.get('finding_name', '')} {cf.get('anatomical_location', '')}".lower()
            cf_tokens = {w for w in re.findall(r"[a-z]{4,}", cf_txt) if w not in {"right", "left", "lobe", "pole", "focal", "simple", "mass", "lesion"}}
            if g_tokens & cf_tokens:
                best_fid = cf_fid
                break
        if best_fid is not None:
            item["finding_id"] = best_fid
        out.append(item)
    return out


def _render_evidence_badge_html(
    ev: Dict[str, Any],
    cal_by_id: Dict[str, Dict[str, Any]],
    gallery_ids: set,
) -> str:
    """Render an inline clickable evidence provenance badge linking to a gallery card."""
    fid = str(ev.get("finding_id") or "").strip()
    if not fid:
        return ""
    slug = _anchor_slug(fid)
    href = f"#finding-card-{slug}" if fid in gallery_ids or slug in gallery_ids else "#visual-imaging-reference"
    parts = [f"#{fid}"]
    if ev.get("z_slice") is not None:
        parts.append(f"Z={ev['z_slice']}")
    if ev.get("measurement_value") is not None:
        unit = str(ev.get("measurement_unit") or "").strip()
        val_s = f"{float(ev['measurement_value']):.1f}"
        parts.append(f"{val_s} {unit}".strip())
    if ev.get("mean_hu") is not None:
        parts.append(f"{float(ev['mean_hu']):.1f} HU")
    src_det_l = str(ev.get("source_detector") or "").lower()
    is_det_source = (
        fid.startswith("org_")
        or src_det_l.startswith("det_hu")
        or src_det_l in {"canonical_organ_atlas", "longitudinal_comparison"}
    )
    if fid.startswith("org_"):
        parts.append("ATLAS_METRIC")
    else:
        ver_s = sanitize_legacy_tier_label(ev.get("verifier_status") or "INDETERMINATE")
        parts.append(ver_s)
    cal_d = cal_by_id.get(fid)
    if isinstance(cal_d, dict):
        parts.append(str(cal_d.get("status") or ("DETERMINISTIC_RULE" if is_det_source else "UNCALIBRATED")))
    elif is_det_source and ev.get("calibrated_confidence") is None:
        parts.append("DETERMINISTIC_RULE")
    else:
        parts.append("UNCALIBRATED" if ev.get("calibrated_confidence") is None else "CALIBRATED")
    return f"<a class='evidence-badge' href='{_esc(href)}'>[{_esc(' · '.join(parts))}]</a>"


LAB_SAFETY_BANNER = (
    "AI DECISION-SUPPORT DRAFT — FOR QUALIFIED RADIOLOGIST REVIEW & SIGN-OFF ONLY "
    "(NOT FOR AUTONOMOUS CLINICAL DIAGNOSIS)"
)


@dataclass(frozen=True)
class ExportedReportPaths:
    """Paths and status from generating HTML and optional PDF draft reports."""

    html_path: str
    pdf_path: Optional[str]
    pdf_status: str  # "GENERATED_REPORTLAB", "GENERATED_WEASYPRINT", or "SKIPPED_NO_PDF_ENGINE"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _encode_png_data_uri(image_path: Optional[str | Path]) -> Optional[str]:
    if not image_path:
        return None
    p = Path(image_path)
    if not p.is_file():
        return None
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val))


def _fmt_confidence_pct(val: Any) -> str:
    """Format confidence percentage safely without ever emitting `None%` or `N/A%`."""
    if val is None or val == "" or str(val).strip().lower() in {"none", "n/a", "nan"}:
        return "N/A (Deterministic)"
    try:
        return f"{float(val):.2f}%"
    except (TypeError, ValueError):
        return f"{val}"


def _render_markdown_to_html(text: str) -> str:
    """Escape HTML and convert `**bold**` Markdown + line breaks into clean `<p>`/`<strong>` HTML."""
    raw = "" if text is None else str(text).strip()
    if not raw:
        return "<p>No narrative findings recorded.</p>"
    paragraphs = re.split(r"\n\s*\n", raw)
    html_parts: List[str] = []
    for para in paragraphs:
        lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
        if not lines:
            continue
        rendered_lines: List[str] = []
        for ln in lines:
            clean_ln = re.sub(r"^[\*\-]\s+", "• ", ln)
            escaped = html.escape(clean_ln)
            escaped = re.sub(r"\*\*([^\*]+?)\*\*", r"<strong>\1</strong>", escaped)
            escaped = escaped.replace("**", "")
            rendered_lines.append(escaped)
        html_parts.append(f"<p style='margin:4px 0;'>{'<br/>'.join(rendered_lines)}</p>")
    return "".join(html_parts) or "<p>No narrative findings recorded.</p>"


def _render_markdown_for_reportlab(text: str) -> str:
    """Escape HTML and convert `**bold**` Markdown into ReportLab `<b>bold</b>` XML tags."""
    escaped = html.escape("" if text is None else str(text))
    escaped = re.sub(r"\*\*([^\*]+?)\*\*", r"<b>\1</b>", escaped)
    escaped = escaped.replace("**", "").replace("\n", "<br/>")
    return escaped


def select_ct_window_for_finding(
    finding_name: str,
    subregion: str = "",
    category: str = "",
) -> Tuple[float, float, str]:
    """
    Select clinically appropriate `(window_width, window_level, label)` per anatomical site:
      - Hepatic findings     : Liver window (`W:150, L:30`)
      - Pulmonary findings   : Lung window (`W:1500, L:-600`)
      - Abdominal/renal/other: Soft-tissue window (`W:400, L:50`)
    """
    txt = f"{finding_name} {subregion} {category}".lower()
    if any(k in txt for k in ("liver", "hepat", "biliary", "gallbladder")):
        return (150.0, 30.0, "Liver W:150 / L:30")
    if any(k in txt for k in ("lung", "pulmonary", "pleura", "pneumothorax", "consolidation")):
        return (1500.0, -600.0, "Lung W:1500 / L:-600")
    return (400.0, 50.0, "Soft Tissue W:400 / L:50")


def _vol_shape_3d(vol: Any) -> Tuple[int, int, int]:
    shape = getattr(vol, "shape", None)
    if shape is not None and len(shape) >= 3:
        return (int(shape[0]), int(shape[1]), int(shape[2]))
    nx = len(vol) if vol else 0
    ny = len(vol[0]) if nx else 0
    nz = len(vol[0][0]) if ny else 0
    return (nx, ny, nz)


def _extract_axial_slice_2d(vol: Any, z_idx: int) -> Any:
    nx, ny, nz = _vol_shape_3d(vol)
    if nx == 0 or ny == 0 or nz == 0:
        return []
    zc = max(0, min(nz - 1, int(z_idx)))
    if getattr(vol, "ndim", 0) == 3:
        return vol[:, :, zc]
    return [[vol[x][y][zc] for y in range(ny)] for x in range(nx)]


def _window_2d_to_pil_rgb(
    slice_2d_oriented: Any,
    window_width: float,
    window_level: float,
    panel_size: int = 320,
) -> Any:
    """Convert a radiologically oriented 2D HU slice into an RGB Pillow image under `(W, L)`."""
    from PIL import Image

    lo = float(window_level) - float(window_width) / 2.0
    hi = float(window_level) + float(window_width) / 2.0
    span = max(hi - lo, 1e-3)

    if getattr(slice_2d_oriented, "ndim", 0) == 2:
        import numpy as np

        arr = np.asarray(slice_2d_oriented, dtype=np.float32)
        u8 = np.round(np.clip((arr - lo) / span, 0.0, 1.0) * 255.0).astype(np.uint8)
        gray = Image.fromarray(u8, mode="L")
    else:
        rows = len(slice_2d_oriented)
        cols = len(slice_2d_oriented[0]) if rows else 0
        if rows == 0 or cols == 0:
            return Image.new("RGB", (panel_size, panel_size), (0, 0, 0))
        buf = bytearray(rows * cols)
        idx = 0
        for row in slice_2d_oriented:
            for val in row:
                fv = float(val)
                if fv <= lo:
                    buf[idx] = 0
                elif fv >= hi:
                    buf[idx] = 255
                else:
                    buf[idx] = int(max(0, min(255, round(((fv - lo) / span) * 255.0))))
                idx += 1
        gray = Image.frombytes("L", (cols, rows), bytes(buf))

    return gray.convert("RGB").resize((panel_size, panel_size), Image.Resampling.BILINEAR)


def _mask_2d_to_pil_l(mask_2d_oriented: Any, panel_size: int = 320) -> Any:
    from PIL import Image

    if getattr(mask_2d_oriented, "ndim", 0) == 2:
        import numpy as np

        u8 = (np.asarray(mask_2d_oriented) > 0).astype(np.uint8) * 255
        ml = Image.fromarray(u8, mode="L")
    else:
        rows = len(mask_2d_oriented)
        cols = len(mask_2d_oriented[0]) if rows else 0
        if rows == 0 or cols == 0:
            return Image.new("L", (panel_size, panel_size), 0)
        buf = bytes(255 if float(v) > 0.0 else 0 for row in mask_2d_oriented for v in row)
        ml = Image.frombytes("L", (cols, rows), buf)
    return ml.resize((panel_size, panel_size), Image.Resampling.NEAREST)


def _draw_panel_tag(img: Any, text: str) -> Any:
    from PIL import Image, ImageDraw, ImageFont

    base = img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    try:
        font = ImageFont.load_default(size=12)
    except TypeError:
        font = ImageFont.load_default()
    tb = draw.textbbox((0, 0), text, font=font)
    tw, th = int(tb[2] - tb[0]), int(tb[3] - tb[1])
    draw.rectangle([6, 6, 16 + tw, 12 + th], fill=(15, 23, 42, 195), outline=(71, 85, 105, 220))
    draw.text((11, 8), text, font=font, fill=(241, 245, 249, 255))
    return Image.alpha_composite(base, overlay).convert("RGB")


def _overlay_lesion_contour_and_callout(
    base_rgb_img: Any,
    mask_2d_oriented: Optional[Any] = None,
    bbox_xyz: Optional[Sequence[int]] = None,
    centroid_xyz: Optional[Sequence[float]] = None,
    vol_shape_xy: Optional[Tuple[int, int]] = None,
    panel_size: int = 320,
    draw_callout: bool = True,
) -> Any:
    """
    Overlay an amber lesion contour (`ImageFilter.MaxFilter`) and a cyan bounding callout box
    using exact pixel alignment under standard radiological axial orientation.
    """
    from PIL import Image, ImageChops, ImageDraw, ImageFilter

    base = base_rgb_img.convert("RGBA")
    overlay = Image.new("RGBA", (panel_size, panel_size), (0, 0, 0, 0))
    call_box: Optional[Tuple[int, int, int, int]] = None

    if mask_2d_oriented is not None:
        mask_l = _mask_2d_to_pil_l(mask_2d_oriented, panel_size=panel_size)
        bbox = mask_l.getbbox()
        if bbox is not None:
            fill_layer = Image.new("RGBA", (panel_size, panel_size), (245, 158, 11, 42))
            overlay.paste(fill_layer, (0, 0), mask_l)
            dilated = mask_l.filter(ImageFilter.MaxFilter(5))
            contour_l = ImageChops.difference(dilated, mask_l)
            contour_layer = Image.new("RGBA", (panel_size, panel_size), (245, 158, 11, 235))
            overlay.paste(contour_layer, (0, 0), contour_l)
            pad = 8
            call_box = (
                max(2, bbox[0] - pad),
                max(2, bbox[1] - pad),
                min(panel_size - 3, bbox[2] + pad),
                min(panel_size - 3, bbox[3] + pad),
            )

    if call_box is None and vol_shape_xy and vol_shape_xy[0] > 0 and vol_shape_xy[1] > 0:
        nx, ny = float(vol_shape_xy[0]), float(vol_shape_xy[1])
        if bbox_xyz and len(bbox_xyz) >= 4:
            x0, x1, y0, y1 = [float(v) for v in bbox_xyz[:4]]
            px0 = int(max(2, ((nx - 1.0 - x1) / nx) * panel_size - 6))
            px1 = int(min(panel_size - 3, ((nx - 0.0 - x0) / nx) * panel_size + 6))
            py0 = int(max(2, ((ny - 1.0 - y1) / ny) * panel_size - 6))
            py1 = int(min(panel_size - 3, ((ny - 0.0 - y0) / ny) * panel_size + 6))
            call_box = (min(px0, px1), min(py0, py1), max(px0, px1), max(py0, py1))
        elif centroid_xyz and len(centroid_xyz) >= 2:
            cx, cy = float(centroid_xyz[0]), float(centroid_xyz[1])
            px = int(round(((nx - 1.0 - cx + 0.5) / nx) * panel_size))
            py = int(round(((ny - 1.0 - cy + 0.5) / ny) * panel_size))
            r = 22
            call_box = (
                max(2, px - r),
                max(2, py - r),
                min(panel_size - 3, px + r),
                min(panel_size - 3, py + r),
            )

    if draw_callout and call_box is not None:
        draw = ImageDraw.Draw(overlay)
        bx0, by0, bx1, by1 = call_box
        draw.rectangle([bx0 - 1, by0 - 1, bx1 + 1, by1 + 1], outline=(8, 12, 18, 190), width=3)
        draw.rectangle([bx0, by0, bx1, by1], outline=(56, 189, 248, 245), width=2)

    return Image.alpha_composite(base, overlay).convert("RGB")


def render_finding_key_slice_png(
    volume_hu: Any,
    peak_z: int,
    output_png_path: str | Path,
    finding_name: str,
    subregion: str = "",
    category: str = "",
    lesion_mask_3d: Optional[Any] = None,
    bbox_xyz: Optional[Sequence[int]] = None,
    centroid_xyz: Optional[Sequence[float]] = None,
    panel_size: int = 320,
) -> Dict[str, Any]:
    """
    Render a side-by-side 2-panel PNG (`Unannotated Source Slice | Lesion Contour Overlay + Bounding Callout`)
    at `peak_z` in clinical CT windowing with standard radiological R/L orientation.
    """
    from PIL import Image, ImageDraw, ImageFont

    nx, ny, nz = _vol_shape_3d(volume_hu)
    zc = max(0, min(max(nz - 1, 0), int(peak_z)))
    ww, wl, wlabel = select_ct_window_for_finding(finding_name, subregion=subregion, category=category)

    slice_2d = orient_slice_radiological(_extract_axial_slice_2d(volume_hu, zc), "axial")
    src_panel = overlay_rl_markers(_window_2d_to_pil_rgb(slice_2d, ww, wl, panel_size=panel_size))

    mask_2d = None
    if lesion_mask_3d is not None and _vol_shape_3d(lesion_mask_3d) == (nx, ny, nz):
        mask_2d = orient_slice_radiological(_extract_axial_slice_2d(lesion_mask_3d, zc), "axial")

    ov_panel = _overlay_lesion_contour_and_callout(
        src_panel.copy(),
        mask_2d_oriented=mask_2d,
        bbox_xyz=bbox_xyz,
        centroid_xyz=centroid_xyz,
        vol_shape_xy=(nx, ny),
        panel_size=panel_size,
        draw_callout=True,
    )
    src_tagged = _draw_panel_tag(src_panel, "Unannotated Source")
    ov_tagged = _draw_panel_tag(ov_panel, "Contour + Callout")

    gap = 4
    header_h = 28
    canvas = Image.new("RGB", (panel_size * 2 + gap, panel_size + header_h), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=13)
    except TypeError:
        font = ImageFont.load_default()
    hdr_txt = f"{finding_name} | {wlabel} | Z={zc}"
    draw.text((10, 6), hdr_txt, font=font, fill=(226, 232, 240))
    canvas.paste(src_tagged, (0, header_h))
    canvas.paste(ov_tagged, (panel_size + gap, header_h))

    dest = Path(output_png_path).expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest)
    return {
        "png_path": str(dest),
        "window_label": wlabel,
        "window_width": ww,
        "window_level": wl,
        "peak_z": zc,
    }


def render_triphasic_comparison_strip_png(
    phase_hu_volumes: Optional[Dict[str, Any]],
    peak_z: int,
    output_png_path: str | Path,
    lesion_mask_3d: Optional[Any] = None,
    bbox_xyz: Optional[Sequence[int]] = None,
    centroid_xyz: Optional[Sequence[float]] = None,
    finding_name: str = "Dominant Focal Lesion",
    subregion: str = "",
    panel_size: int = 300,
) -> Optional[Dict[str, Any]]:
    """
    Render a 3-panel side-by-side PNG (`Non-Contrast | Arterial | Portal Venous`) at the
    identical co-registered `peak_z` slice in Liver window (`W:150, L:30`), with a subtle
    lesion contour overlay on the Portal Venous panel.
    """
    if not isinstance(phase_hu_volumes, dict):
        return None
    ordered_specs = [
        ("non_contrast", "Non-Contrast"),
        ("arterial", "Arterial"),
        ("portal_venous", "Portal Venous"),
        ("delayed", "Delayed"),
    ]
    avail = [(k, lbl, phase_hu_volumes[k]) for k, lbl in ordered_specs if phase_hu_volumes.get(k) is not None][:3]
    if len(avail) < 2:
        return None

    from PIL import Image, ImageDraw, ImageFont

    ww, wl, wlabel = (150.0, 30.0, "Liver W:150 / L:30")
    panels: List[Any] = []
    contour_target_key = "portal_venous" if any(k == "portal_venous" for k, _, _ in avail) else avail[-1][0]

    for pkey, plabel, pvol in avail:
        nx, ny, nz = _vol_shape_3d(pvol)
        zc = max(0, min(max(nz - 1, 0), int(peak_z)))
        sl_2d = orient_slice_radiological(_extract_axial_slice_2d(pvol, zc), "axial")
        p_img = overlay_rl_markers(_window_2d_to_pil_rgb(sl_2d, ww, wl, panel_size=panel_size))
        if pkey == contour_target_key:
            mask_2d = None
            if lesion_mask_3d is not None and _vol_shape_3d(lesion_mask_3d) == (nx, ny, nz):
                mask_2d = orient_slice_radiological(_extract_axial_slice_2d(lesion_mask_3d, zc), "axial")
            p_img = _overlay_lesion_contour_and_callout(
                p_img,
                mask_2d_oriented=mask_2d,
                bbox_xyz=bbox_xyz,
                centroid_xyz=centroid_xyz,
                vol_shape_xy=(nx, ny),
                panel_size=panel_size,
                draw_callout=False,
            )
            p_img = _draw_panel_tag(p_img, f"{plabel} (Contour)")
        else:
            p_img = _draw_panel_tag(p_img, plabel)
        panels.append(p_img)

    gap = 4
    header_h = 28
    total_w = len(panels) * panel_size + (len(panels) - 1) * gap
    canvas = Image.new("RGB", (total_w, panel_size + header_h), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=13)
    except TypeError:
        font = ImageFont.load_default()
    phase_hdr = " | ".join(lbl for _, lbl, _ in avail)
    sub_suffix = f" ({subregion})" if subregion and subregion != "unspecified CT region" else ""
    draw.text((10, 6), f"Triphasic Comparison: {finding_name}{sub_suffix} | {phase_hdr} | {wlabel} | Z={peak_z}", font=font, fill=(226, 232, 240))
    for i, p_img in enumerate(panels):
        canvas.paste(p_img, (i * (panel_size + gap), header_h))

    dest = Path(output_png_path).expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest)
    caption = (
        f"Triphasic Co-Registered Comparison ({phase_hdr}): {finding_name}{sub_suffix} — "
        f"{wlabel}, Z={peak_z} (Contour on Portal Venous)"
    )
    return {
        "png_path": str(dest),
        "phases": [lbl for _, lbl, _ in avail],
        "peak_z": int(peak_z),
        "window_label": wlabel,
        "caption": caption,
    }


def _slugify_finding(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", str(text or "finding").lower()).strip("_")
    return cleaned[:40] or "finding"


def generate_finding_visual_gallery(
    volume_hu: Optional[Any],
    output_dir: str | Path,
    stage4_classifications: Optional[Dict[str, Any]] = None,
    verified_lesions: Optional[Sequence[Dict[str, Any]]] = None,
    verified_masks: Optional[Dict[str, Any]] = None,
    organ_panel: Optional[Dict[str, Any]] = None,
    phase_hu_volumes: Optional[Dict[str, Any]] = None,
    max_stage4_findings: int = 6,
    min_cyst_diameter_mm: float = 8.0,
    panel_size: int = 320,
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """
    Build per-finding 2-panel key-slice PNGs (up to `max_stage4_findings` Stage 4 findings +
    verified deterministic cysts >= `min_cyst_diameter_mm`) and an optional triphasic comparison
    strip for the dominant focal lesion.
    """
    if volume_hu is None:
        return [], None

    _, _, nz = _vol_shape_3d(volume_hu)
    if nz == 0:
        return [], None

    out_dir = Path(output_dir).expanduser().resolve() / "finding_gallery"
    out_dir.mkdir(parents=True, exist_ok=True)
    masks_map = verified_masks if isinstance(verified_masks, dict) else {}

    # Map Stage 3 verified lesions by prompt so slice/bbox/centroid are always enriched
    s3_by_name: Dict[str, Dict[str, Any]] = {}
    for item in verified_lesions or []:
        if isinstance(item, dict):
            key = str(item.get("prompt") or item.get("finding_name") or "").strip().lower()
            if key and key not in s3_by_name:
                s3_by_name[key] = item

    s4_raw = list((stage4_classifications or {}).get("classified_findings") or []) if isinstance(stage4_classifications, dict) else []

    def _priority_rank(c: Dict[str, Any]) -> Tuple[int, float]:
        cat = str(c.get("lesion_category") or "").lower()
        fn = str(c.get("finding_name") or "").lower()
        prio = 0 if ("hepatic_mass" in cat or "liver" in fn or "mass" in cat or "pulmonary" in cat) else 1
        diam = c.get("largest_diameter_mm") if c.get("largest_diameter_mm") is not None else c.get("max_3d_diameter_mm")
        return (prio, -(float(diam) if diam is not None else 0.0))

    s4_sorted = sorted([c for c in s4_raw if isinstance(c, dict)], key=_priority_rank)[: max(0, int(max_stage4_findings))]

    candidates: List[Dict[str, Any]] = []
    seen_organ_slice = set()

    for c in s4_sorted:
        fname = str(c.get("finding_name") or "Finding").strip()
        s3_match = s3_by_name.get(fname.lower(), {})
        largest = s3_match.get("largest_lesion") or {}
        peak_z = c.get("slice_index")
        if peak_z is None:
            peak_z = largest.get("slice_index") if largest.get("slice_index") is not None else s3_match.get("slice_index")
        if peak_z is None:
            peak_z = nz // 2
        subreg = clean_location_phrase(
            c.get("subregion_location") or s3_match.get("anatomical_subregion") or s3_match.get("anatomical_location")
        )
        diam = c.get("largest_diameter_mm") if c.get("largest_diameter_mm") is not None else s3_match.get("max_3d_diameter_mm")
        vol = c.get("total_volume_cc") if c.get("total_volume_cc") is not None else s3_match.get("total_volume_cc")
        mean_hu = c.get("mean_hu") if c.get("mean_hu") is not None else s3_match.get("mean_hu")
        mask_obj = masks_map.get(fname)
        if mask_obj is None:
            mask_obj = masks_map.get(s3_match.get("prompt", ""))
        bbox_xyz = largest.get("bbox_xyz") or s3_match.get("bbox_xyz")
        cent_xyz = largest.get("centroid_voxel") or s3_match.get("centroid_voxel")

        org_hint = subreg.split("(")[0].strip().lower()
        seen_organ_slice.add((org_hint, int(peak_z)))
        candidates.append(
            {
                "finding_id": str(c.get("finding_id") or s3_match.get("finding_id") or f"pf_{len(candidates) + 1:02d}"),
                "finding_name": fname,
                "category": str(c.get("lesion_category") or ""),
                "subregion": subreg,
                "peak_z": int(peak_z),
                "largest_3d_diameter_mm": diam,
                "volume_cc": vol,
                "mean_hu": mean_hu,
                "mask_3d": mask_obj,
                "bbox_xyz": bbox_xyz,
                "centroid_voxel": cent_xyz,
            }
        )

    # Include verified deterministic cysts >= min_cyst_diameter_mm (8 mm) not already represented
    cyst_list = (organ_panel or {}).get("cyst_findings", []) if isinstance(organ_panel, dict) else []
    for cy_idx, cy in enumerate(cyst_list, start=1):
        if not isinstance(cy, dict):
            continue
        diam_v = cy.get("max_3d_diameter_mm")
        if diam_v is None or float(diam_v) < float(min_cyst_diameter_mm):
            continue
        pz = int(cy["slice_index"]) if cy.get("slice_index") is not None else (nz // 2)
        subreg = clean_location_phrase(cy.get("subregion") or cy.get("anatomical_location"))
        org_hint = str(cy.get("organ") or subreg).replace("_", " ").split("(")[0].strip().lower()
        if any((org_hint in sk or sk in org_hint) and abs(sz - pz) <= 2 for sk, sz in seen_organ_slice):
            continue
        seen_organ_slice.add((org_hint, pz))
        candidates.append(
            {
                "finding_id": str(cy.get("finding_id") or f"det_cyst_{cy_idx:02d}"),
                "finding_name": str(cy.get("finding_name") or "simple cyst").strip(),
                "category": "simple_cyst",
                "subregion": subreg,
                "peak_z": pz,
                "largest_3d_diameter_mm": diam_v,
                "volume_cc": cy.get("volume_cc"),
                "mean_hu": cy.get("mean_hu"),
                "mask_3d": None,
                "bbox_xyz": cy.get("bbox_xyz"),
                "centroid_voxel": cy.get("centroid_voxel"),
            }
        )

    gallery_items: List[Dict[str, Any]] = []
    for idx, cand in enumerate(candidates, start=1):
        slug = _slugify_finding(cand["finding_name"])
        out_png = out_dir / f"finding_{idx:02d}_{slug}_z{cand['peak_z']:03d}.png"
        render_info = render_finding_key_slice_png(
            volume_hu=volume_hu,
            peak_z=cand["peak_z"],
            output_png_path=out_png,
            finding_name=cand["finding_name"],
            subregion=cand["subregion"],
            category=cand["category"],
            lesion_mask_3d=cand["mask_3d"],
            bbox_xyz=cand["bbox_xyz"],
            centroid_xyz=cand["centroid_voxel"],
            panel_size=panel_size,
        )
        diam_s = f"{float(cand['largest_3d_diameter_mm']):.1f} mm" if cand["largest_3d_diameter_mm"] is not None else "—"
        vol_s = f"{float(cand['volume_cc']):.2f} cc" if cand["volume_cc"] is not None else "—"
        hu_s = f"{float(cand['mean_hu']):.1f} HU" if cand["mean_hu"] is not None else "—"
        caption = (
            f"{cand['finding_name']} — {cand['subregion']} | Z={render_info['peak_z']} | "
            f"Max 3D: {diam_s} | Vol: {vol_s} | Mean: {hu_s} ({render_info['window_label']})"
        )
        gallery_items.append(
            {
                "finding_id": str(cand.get("finding_id") or f"finding_{idx:02d}"),
                "finding_name": cand["finding_name"],
                "subregion": cand["subregion"],
                "category": cand["category"],
                "peak_z": render_info["peak_z"],
                "largest_3d_diameter_mm": cand["largest_3d_diameter_mm"],
                "volume_cc": cand["volume_cc"],
                "mean_hu": cand["mean_hu"],
                "window_label": render_info["window_label"],
                "png_path": render_info["png_path"],
                "caption": caption,
            }
        )

    # Dominant focal lesion triphasic comparison strip when >= 2 co-registered phases exist
    triphasic_info: Optional[Dict[str, Any]] = None
    if candidates and isinstance(phase_hu_volumes, dict) and sum(1 for v in phase_hu_volumes.values() if v is not None) >= 2:
        dom = next(
            (c for c in candidates if "hepatic" in c["finding_name"].lower() or "liver" in c["finding_name"].lower() or "mass" in c["category"].lower()),
            candidates[0],
        )
        tri_png = out_dir / f"triphasic_comparison_z{int(dom['peak_z']):03d}.png"
        triphasic_info = render_triphasic_comparison_strip_png(
            phase_hu_volumes=phase_hu_volumes,
            peak_z=int(dom["peak_z"]),
            output_png_path=tri_png,
            lesion_mask_3d=dom.get("mask_3d"),
            bbox_xyz=dom.get("bbox_xyz"),
            centroid_xyz=dom.get("centroid_voxel"),
            finding_name=dom["finding_name"],
            subregion=dom["subregion"],
            panel_size=max(260, int(panel_size) - 20),
        )

    return gallery_items, triphasic_info


def build_draft_report_html(
    report: Dict[str, Any],
    measurements_payload: Dict[str, Any],
    consensus: Optional[Dict[str, Any]],
    audit_log: Optional[Dict[str, Any]],
    key_slices_png: Optional[str | Path] = None,
    pathology_key_slices_png: Optional[str | Path] = None,
    merlin_screening: Optional[Dict[str, Any]] = None,
    organ_panel: Optional[Dict[str, Any]] = None,
    pathology_findings: Optional[List[Dict[str, Any]]] = None,
    pathology_payload: Optional[Dict[str, Any]] = None,
    stage4_classifications: Optional[Dict[str, Any]] = None,
    multiphase_summary: Optional[Dict[str, Any]] = None,
    multiphase_lesion_png: Optional[str | Path] = None,
    multiphase_lesion_caption: Optional[str] = None,
    finding_gallery: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Render a self-contained, offline-printable B2B clinical HTML draft report."""
    report = report if isinstance(report, dict) else {}
    measurements_payload = measurements_payload if isinstance(measurements_payload, dict) else {}
    study_meta = measurements_payload.get("study_metadata") or {}
    m1 = measurements_payload.get("measurement") or {}
    m2_block = measurements_payload.get("model2_nnunet_baseline") or {}
    m2 = m2_block.get("measurement") if isinstance(m2_block.get("measurement"), dict) else None
    pathology = measurements_payload.get("pathology_assessment")
    gt_bench = measurements_payload.get("ground_truth_benchmark")

    ima = (consensus or {}).get("inter_model_agreement", {})
    cons_state_raw = str(ima.get("overall_agreement_state", "SINGLE_MODEL"))
    cons_state = sanitize_legacy_tier_label(cons_state_raw)
    dice_pct = ima.get("spatial_dice_pct")
    ev_gate = report.get("evidence_gate") if isinstance(report.get("evidence_gate"), dict) else {}
    unverified_notes = report.get("unverified_vlm_notes") if isinstance(report.get("unverified_vlm_notes"), list) else []
    ev_sentences = report.get("evidence_linked_sentences") if isinstance(report.get("evidence_linked_sentences"), list) else []
    unable_list = (
        report.get("unable_to_assess")
        if isinstance(report.get("unable_to_assess"), list) and report.get("unable_to_assess")
        else ((consensus or {}).get("unable_to_assess") or [])
    )
    ng = (audit_log or {}).get("numeric_guard")
    ng_status = (audit_log or {}).get("numeric_guard_status")
    if isinstance(ng, dict) or ng_status is not None:
        ng_passed = (
            bool(ng.get("numeric_guard_passed", True))
            if isinstance(ng, dict)
            else (str(ng_status).upper() == "PASSED")
        )
        audit_badge_label = "NUMERIC GUARD"
        audit_status = str(ng_status or ("PASSED" if ng_passed else "FLAGGED")).upper()
        audit_badge_cls = "badge-emerald" if audit_status == "PASSED" else "badge-red"
    else:
        audit_badge_label = "CRITIC AUDIT"
        audit_status = str((audit_log or {}).get("audit_status", "UNAVAILABLE"))
        audit_badge_cls = "badge-emerald" if audit_status == "PASSED" else "badge-red"
    ts_utc = str((audit_log or {}).get("timestamp_utc", ""))

    if ev_gate:
        q_cnt = int(ev_gate.get("quarantined_count") or 0)
        d_cnt = int(ev_gate.get("dropped_count") or 0)
        if ev_gate.get("passed"):
            ev_badge_txt = "EVIDENCE GATE: PASSED"
            ev_badge_cls = "badge-emerald"
        elif d_cnt > 0:
            ev_badge_txt = f"EVIDENCE GATE: STRICT DROPPED ({d_cnt})"
            ev_badge_cls = "badge-amber"
        else:
            ev_badge_txt = f"EVIDENCE GATE: QUARANTINED ({q_cnt})"
            ev_badge_cls = "badge-amber"
    else:
        ev_badge_txt = f"ALIGNMENT: {cons_state}{f' (Dice {dice_pct:.2f}%)' if dice_pct is not None else ''}"
        ev_badge_cls = (
            "badge-emerald"
            if "CONCORDANT" in cons_state
            else ("badge-teal" if "PARTIAL" in cons_state else "badge-amber")
        )

    # Derive global calibration summary badge (never fabricates calibrated status)
    rep_pfs_init = report.get("pathology_findings") or []
    cal_by_id: Dict[str, Dict[str, Any]] = {}
    if isinstance(ev_gate.get("calibrated_by_id"), dict):
        for k_cid, v_cid in ev_gate["calibrated_by_id"].items():
            if isinstance(v_cid, dict):
                cal_by_id[str(k_cid)] = dict(v_cid)
    has_calibrated = False
    for pitem in list(pathology_findings or []) + list(rep_pfs_init):
        if isinstance(pitem, dict):
            pfid = str(pitem.get("finding_id") or "")
            pcal = pitem.get("calibrated_confidence")
            if isinstance(pcal, dict):
                if pfid:
                    cal_by_id[pfid] = pcal
                if str(pcal.get("status") or "").upper() == "CALIBRATED" and int(pcal.get("calibration_sample_n") or 0) > 0:
                    has_calibrated = True
    cal_meta = report.get("calibration_metadata") if isinstance(report.get("calibration_metadata"), dict) else {}
    active_op = str(
        cal_meta.get("operating_point")
        or (audit_log or {}).get("operating_point")
        or "balanced_youden"
    ).strip()
    if str(cal_meta.get("status") or "").upper() == "CALIBRATED":
        has_calibrated = True
    cal_badge_base = "CALIBRATION: CALIBRATED" if has_calibrated else "CALIBRATION: UNCALIBRATED (n=0)"
    cal_badge_txt = f"{cal_badge_base} | OP: {active_op}"
    cal_badge_cls = "badge-teal" if has_calibrated else "badge-slate"

    # Build lookup of gallery anchor IDs and sentence -> inline evidence badges
    gallery_ids: set = set()
    for gitem in finding_gallery or []:
        if isinstance(gitem, dict):
            gfid = str(gitem.get("finding_id") or "")
            if gfid:
                gallery_ids.add(gfid)
                gallery_ids.add(_anchor_slug(gfid))

    sent_links_map: Dict[str, List[Dict[str, Any]]] = {}
    for es in ev_sentences:
        if isinstance(es, dict) and not es.get("quarantined"):
            lnks = es.get("evidence_links") or []
            if lnks:
                key = " ".join(str(es.get("text") or "").strip().split()).lower()
                if key:
                    sent_links_map[key] = [x for x in lnks if isinstance(x, dict)]

    def _badges_for_text(txt: str) -> str:
        key = " ".join(str(txt or "").strip().split()).lower()
        clean_key = re.sub(r"^\d+[\.\)]\s*", "", key).strip()
        lnks = sent_links_map.get(key) or sent_links_map.get(clean_key) or []
        if not lnks:
            return ""
        return " " + " ".join(_render_evidence_badge_html(ev, cal_by_id, gallery_ids) for ev in lnks)

    key_uri = _encode_png_data_uri(key_slices_png)
    path_uri = _encode_png_data_uri(pathology_key_slices_png)

    technique_text = report.get("technique") or report.get("exam_and_technique") or "CT Scan"
    indication_text = report.get("clinical_indication", "Diagnostic CT evaluation")
    findings_text = report.get("findings", "")
    uncertainty_text = report.get("uncertainty_and_limitations", "")
    impressions = report.get("impression", [])
    if not isinstance(impressions, list):
        impressions = [str(impressions)]
    discordance_alerts = report.get("discordance_alerts", [])
    if not isinstance(discordance_alerts, list):
        discordance_alerts = [str(discordance_alerts)] if discordance_alerts else []

    # Build 3-Model Quantitative Metrics Table Rows
    model_rows: List[str] = []
    if m1:
        model_rows.append(
            f"<tr><td><strong>{_esc(m1.get('model_name', 'nnU-Net v2 / TotalSegmentator'))}</strong></td>"
            f"<td>{_esc(m1.get('prompt'))}</td>"
            f"<td>{'YES' if m1.get('detected') else 'NO'}</td>"
            f"<td>{_esc(_fmt_confidence_pct(m1.get('mean_probability_pct')))}</td>"
            f"<td>{_safe_float(m1.get('volume_cc')):.2f} cc</td>"
            f"<td>{_safe_float(m1.get('max_diameter_mm')):.2f} mm</td></tr>"
        )
    if m2_block:
        if m2:
            model_rows.append(
                f"<tr><td><strong>{_esc(m2_block.get('model_name', 'MONAI / nnU-Net v2'))}</strong></td>"
                f"<td>{_esc(m2.get('prompt'))}</td>"
                f"<td>{'YES' if m2.get('detected') else 'NO'}</td>"
                f"<td>{_esc(_fmt_confidence_pct(m2.get('mean_probability_pct')))}</td>"
                f"<td>{_safe_float(m2.get('volume_cc')):.2f} cc</td>"
                f"<td>{_safe_float(m2.get('max_diameter_mm')):.2f} mm</td></tr>"
            )
        else:
            model_rows.append(
                f"<tr><td><strong>{_esc(m2_block.get('model_name', 'nnU-Net v2'))}</strong></td>"
                f"<td>{_esc(m2_block.get('prompt'))}</td>"
                f"<td colspan='4'>{_esc(m2_block.get('status', 'NOT_AVAILABLE'))}: {_esc(m2_block.get('status_reason', ''))}</td></tr>"
            )
    mg_pass = (audit_log or {}).get("medgemma_blinded_visual_pass") or {}
    if mg_pass:
        model_rows.append(
            f"<tr><td><strong>MedGemma 2 E4B (Blinded Visual)</strong></td>"
            f"<td>{_esc(mg_pass.get('prompt'))}</td>"
            f"<td>{'YES' if mg_pass.get('target_visually_present') else 'NO'}</td>"
            f"<td>{_esc(_fmt_confidence_pct(mg_pass.get('token_probability_pct')))}</td>"
            f"<td>—</td><td>—</td></tr>"
        )

    # Multi-Pathology Sweep Findings Table + Thumbnails (clean 1-dec formatting, zero None strings)
    rep_pfs = report.get("pathology_findings") or []
    sweep_rows_src = pathology_findings if pathology_findings else ([p for p in rep_pfs if isinstance(p, dict)] or [])
    pathology_html = ""
    extra_path_thumbs = ""
    if sweep_rows_src:
        p_tr: List[str] = []
        for idx_p, item in enumerate(sweep_rows_src, start=1):
            pname = item.get("finding_name") or item.get("prompt") or item.get("finding") or f"Finding {idx_p}"
            ploc = clean_location_phrase(item.get("anatomical_location") or item.get("anatomical_subregion"))
            pvol = item.get("volume_cc") if item.get("volume_cc") is not None else item.get("lesion_volume_cc")
            pdiam = item.get("max_3d_diameter_mm") if item.get("max_3d_diameter_mm") is not None else item.get("lesion_max_3d_diameter_mm")
            phu = item.get("mean_hu")
            pz = item.get("slice_index")
            pcnt = item.get("lesion_count")
            patten = item.get("attenuation_characterization") or "—"
            ptier_raw = item.get("verifier_status") or item.get("consensus_tier", "INDETERMINATE_NEEDS_REVIEW")
            ptier = sanitize_legacy_tier_label(ptier_raw)
            cal_lbl = format_calibrated_confidence_label(item.get("calibrated_confidence"))
            pmods = ", ".join(item.get("supporting_models", [item.get("source_model", "nnU-Net v2 / HU Gate")]))
            pfid = str(item.get("finding_id") or "")
            fid_html = f"<a class='evidence-badge' href='#finding-card-{_esc(_anchor_slug(pfid))}'>[#{_esc(pfid)}]</a> " if pfid and (pfid in gallery_ids or _anchor_slug(pfid) in gallery_ids) else (f"<small>[#{_esc(pfid)}]</small> " if pfid else "")
            cnt_badge = f" ({pcnt} foci)" if pcnt and int(pcnt) > 1 else ""
            hu_disp = f"{float(phu):.1f} HU" if phu is not None else "—"
            p_tr.append(
                f"<tr><td>{fid_html}<strong>{_esc(pname)}{_esc(cnt_badge)}</strong><br/><small>{_esc(patten)}</small></td>"
                f"<td>{_esc(ploc)}</td>"
                f"<td>{f'{float(pvol):.1f} cc' if pvol is not None else '—'}</td>"
                f"<td>{f'{float(pdiam):.1f} mm' if pdiam is not None else '—'}</td>"
                f"<td>{hu_disp}</td>"
                f"<td>{_esc(pz if pz is not None else '—')}</td>"
                f"<td><strong>{_esc(ptier)}</strong><br/><small>{_esc(cal_lbl)}<br/>{_esc(pmods)}</small></td></tr>"
            )
            thumb_uri = _encode_png_data_uri(item.get("key_slices_png"))
            if thumb_uri:
                extra_path_thumbs += (
                    f"<div class='img-wrap'><p class='caption'>{_esc(pname)} ({_esc(ploc)}, {hu_disp})</p>"
                    f"<img src='{thumb_uri}' alt='{_esc(pname)} Slices'/></div>"
                )
        pathology_html = f"""
        <div class="section">
          <h3>Detected Pathology, Tumor &amp; Fluid Findings</h3>
          <table>
            <thead><tr><th>Finding &amp; Attenuation</th><th>Anatomical Location</th><th>Volume</th><th>Largest 3D Diam</th><th>Mean HU</th><th>Peak Z</th><th>Verification &amp; Calibrated Confidence</th></tr></thead>
            <tbody>{''.join(p_tr)}</tbody>
          </table>
        </div>
        """
    elif isinstance(pathology, dict):
        pathology_html = f"""
        <div class="section">
          <h3>Pathology / Lesion Quantitative Assessment</h3>
          <table>
            <thead><tr><th>Pathology Target</th><th>Detected</th><th>Confidence</th><th>Lesion Volume</th><th>Max 3D Diam</th><th>Max Axial Diam</th><th>Centroid (voxel)</th></tr></thead>
            <tbody>
              <tr>
                <td><strong>{_esc(pathology.get('prompt'))}</strong></td>
                <td>{'YES' if pathology.get('detected') else 'NO'}</td>
                <td>{_fmt_confidence_pct(pathology.get('mean_probability_pct'))}</td>
                <td>{float(pathology.get('volume_cc', 0.0)):.1f} cc</td>
                <td>{float(pathology.get('max_diameter_mm', 0.0)):.1f} mm</td>
                <td>{float(pathology.get('max_axial_diameter_mm', 0.0)):.1f} mm</td>
                <td>{_esc(pathology.get('centroid_voxel'))}</td>
              </tr>
            </tbody>
          </table>
        </div>
        """

    # Multi-Organ HU Biomarkers, Calcifications, Cysts & Diffuse Disease Flags (`organ_panel.json`)
    organ_panel_html = ""
    org_map = (organ_panel or {}).get("organs", {}) if isinstance(organ_panel, dict) else {}
    diff_flags = (organ_panel or {}).get("diffuse_disease_flags", []) if isinstance(organ_panel, dict) else []
    det_cysts = (organ_panel or {}).get("cyst_findings", []) if isinstance(organ_panel, dict) else []
    det_hepatic_masses = (organ_panel or {}).get("hepatic_mass_findings", []) if isinstance(organ_panel, dict) else []
    if org_map or diff_flags or det_cysts or det_hepatic_masses:
        def _fmt_hu_cell(val: Any) -> str:
            return f"{float(val):.1f}" if val is not None else "—"

        org_rows = "".join(
            f"<tr><td><strong>{_esc(k.replace('_', ' ').title())}</strong></td>"
            f"<td>{_safe_float(v.get('volume_cc')):.1f} cc</td>"
            f"<td>{_safe_float(v.get('max_3d_diameter_mm')):.1f} mm</td>"
            f"<td>{_fmt_hu_cell(v.get('mean_hu'))}</td>"
            f"<td>{_fmt_hu_cell(v.get('median_hu'))}</td>"
            f"<td>{_fmt_hu_cell(v.get('iqr_hu'))}</td></tr>"
            for k, v in org_map.items()
            if isinstance(v, dict)
        )
        all_flag_li = [
            f"<li><strong>FOCAL_HEPATIC_MASS_SCREEN:</strong> {_esc(hm.get('detail'))}</li>"
            for hm in det_hepatic_masses
        ] + [
            f"<li><strong>{_esc(f.get('flag_type'))}:</strong> {_esc(f.get('detail'))}</li>"
            for f in diff_flags
        ] + [
            f"<li><strong>DETERMINISTIC_CYST_SCREEN:</strong> {_esc(c.get('detail'))}</li>"
            for c in det_cysts
        ]
        flag_ul = (
            f"<ul style='margin:6px 0 0 18px; color:#92400e;'>{''.join(all_flag_li)}</ul>"
            if all_flag_li
            else "<p class='meta-line'>No automated diffuse HU, calcification, cyst, or organomegaly flags triggered.</p>"
        )
        organ_panel_html = f"""
        <div class="section">
          <h3>Multi-Organ Quantitative &amp; HU Biomarker Panel</h3>
          {f"<table><thead><tr><th>Organ</th><th>Volume</th><th>Max 3D Diam</th><th>Mean HU</th><th>Median HU</th><th>IQR HU</th></tr></thead><tbody>{org_rows}</tbody></table>" if org_rows else ""}
          {flag_ul}
        </div>
        """

    # RSNA Findings By Organ System
    sys_block = report.get("findings_by_system") or {}
    systems_html = ""
    if isinstance(sys_block, dict) and any(str(v).strip() for v in sys_block.values()):
        sys_rows = "".join(
            f"<tr><td style='width:26%;'><strong>{_esc(sk.replace('_', ' ').title())}</strong></td><td>{_esc(sv)}</td></tr>"
            for sk, sv in sys_block.items()
            if str(sv).strip()
        )
        systems_html = f"""
        <div class="section">
          <h3>Structured Findings by Organ System (RSNA)</h3>
          <table><tbody>{sys_rows}</tbody></table>
        </div>
        """

    # Structured Diagnostic Synthesis & Differential Considerations (v2.6)
    diff_list = report.get("differential_diagnoses") or []
    differentials_html = ""
    if isinstance(diff_list, list) and diff_list:
        d_rows = []
        for d in diff_list:
            if not isinstance(d, dict):
                continue
            ranked = ", ".join(_esc(r) for r in (d.get("ranked_differentials") or []))
            d_rows.append(
                f"<tr><td><strong>{_esc(d.get('primary_finding'))}</strong></td>"
                f"<td>{ranked}</td>"
                f"<td>{_esc(d.get('supporting_imaging_features'))}</td>"
                f"<td>{_esc(d.get('suggested_followup'))}</td></tr>"
            )
        if d_rows:
            differentials_html = f"""
            <div class="section">
              <h3>Structured Diagnostic Synthesis &amp; Differential Considerations (For Radiologist Review)</h3>
              <table>
                <thead><tr><th>Primary Finding</th><th>Ranked Differentials</th><th>Supporting Features</th><th>Suggested Follow-Up</th></tr></thead>
                <tbody>{''.join(d_rows)}</tbody>
              </table>
            </div>
            """

    merlin_html = ""
    if isinstance(merlin_screening, dict) and merlin_screening.get("status") == "COMPLETED":
        top_f = merlin_screening.get("top_findings", [])
        if top_f:
            rows = "".join(
                f"<tr><td>{_esc(item.get('label'))}</td><td>{float(item.get('probability_pct', 0.0)):.2f}%</td></tr>"
                for item in top_f
            )
            merlin_html = f"""
            <div class="section">
              <h3>Whole-Volume 3D Screening (Stanford Merlin)</h3>
              <table><thead><tr><th>3D Phenotype / Finding</th><th>Probability</th></tr></thead><tbody>{rows}</tbody></table>
            </div>
            """

    gt_html = ""
    if isinstance(gt_bench, dict):
        gt_html = (
            f"<p class='meta-line'><strong>Reference Ground-Truth Benchmark:</strong> "
            f"Dice = {_esc(gt_bench.get('dice_score'))} | HD95 = {_esc(gt_bench.get('hd95_mm'))} mm | "
            f"Volume Error = {_esc(gt_bench.get('volume_relative_error_pct'))}%</p>"
        )

    disc_html = ""
    disc_list = (consensus or {}).get("discordant_or_contradicted_findings", [])
    seen_alert_keys = set()
    alert_li_parts: List[str] = []
    for d in disc_list:
        if not isinstance(d, dict):
            continue
        obs = str(d.get("observing_model", "Model"))
        reason_txt = str(d.get("discordance_reason") or d.get("finding") or "").strip()
        f_key = " ".join(str(d.get("finding") or reason_txt).lower().split())
        if not f_key or f_key in seen_alert_keys:
            continue
        seen_alert_keys.add(f_key)
        p_txt = _fmt_confidence_pct(d.get("probability_pct"))
        alert_li_parts.append(f"<li><strong>{_esc(obs)}</strong> ({_esc(p_txt)}): {_esc(reason_txt)}</li>")
    for a in discordance_alerts:
        a_str = str(a).strip()
        a_key = " ".join(a_str.lower().split())
        if a_str and a_key not in seen_alert_keys:
            seen_alert_keys.add(a_key)
            alert_li_parts.append(f"<li>{_esc(a_str)}</li>")
    if alert_li_parts:
        disc_html = f"""
        <div class="section warn-box">
          <h3>Discordance &amp; Single-Model Alerts</h3>
          <ul>{''.join(alert_li_parts)}</ul>
        </div>
        """

    img_blocks = ""
    if key_uri:
        img_blocks += f"<div class='img-wrap'><p class='caption'>Organ Key Orthogonal Slices (Axial | Coronal | Sagittal)</p><img src='{key_uri}' alt='Key CT Slices'/></div>"
    mp_uri = _encode_png_data_uri(multiphase_lesion_png)
    if mp_uri:
        mp_cap = multiphase_lesion_caption or "Multi-Phase Co-Registered Lesion Comparison (Radiological Convention R/L)"
        img_blocks += f"<div class='img-wrap'><p class='caption'>{_esc(mp_cap)}</p><img src='{mp_uri}' alt='Multi-Phase Lesion Slices'/></div>"

    gallery_cards: List[str] = []
    seen_gallery_uris = set()
    for gitem in finding_gallery or []:
        if not isinstance(gitem, dict):
            continue
        g_uri = _encode_png_data_uri(gitem.get("png_path"))
        if not g_uri or g_uri in seen_gallery_uris:
            continue
        seen_gallery_uris.add(g_uri)
        g_cap = gitem.get("caption") or f"{gitem.get('finding_name', 'Finding')} (Z={gitem.get('peak_z', '—')})"
        g_alt = gitem.get("finding_name") or "Finding Key Slice"
        gfid = str(gitem.get("finding_id") or "")
        card_id_attr = f" id='finding-card-{_esc(_anchor_slug(gfid))}'" if gfid else ""
        gallery_cards.append(
            f"<div class='finding-card'{card_id_attr}><img src='{g_uri}' alt='{_esc(g_alt)}'/><p class='caption'>{_esc(g_cap)}</p></div>"
        )

    if gallery_cards:
        img_blocks += f"<div class='finding-gallery'>{''.join(gallery_cards)}</div>"
    elif path_uri and not extra_path_thumbs:
        img_blocks += f"<div class='img-wrap'><p class='caption'>Peak-Lesion Orthogonal Slices (Amber Contour = Lesion)</p><img src='{path_uri}' alt='Pathology CT Slices'/></div>"
    elif extra_path_thumbs:
        img_blocks += extra_path_thumbs

    stage4_html = ""
    s4_items = (stage4_classifications or {}).get("classified_findings", []) if isinstance(stage4_classifications, dict) else []
    if s4_items:
        s4_rows = "".join(
            f"<tr><td><strong>{_esc(c.get('finding_name'))}</strong></td>"
            f"<td>{_esc(c.get('lesion_category'))}</td>"
            f"<td>{_esc(c.get('subregion_location'))}</td>"
            f"<td>{_esc(sanitize_legacy_tier_label(c.get('verifier_status') or c.get('consensus_tier')))}<br/><small>{_esc(format_calibrated_confidence_label(c.get('calibrated_confidence')))}</small></td>"
            f"<td>{_esc(((c.get('multiphase_curve') or {}).get('enhancement_pattern')) or 'single_phase')}</td></tr>"
            for c in s4_items
            if isinstance(c, dict)
        )
        stage4_html = (
            "<div class='section'><h3>Stage 4 Lesion Classification &amp; Enhancement Pattern</h3>"
            f"<table><thead><tr><th>Finding</th><th>Category</th><th>Subregion</th><th>Verification &amp; Calibration</th><th>Enhancement</th></tr></thead><tbody>{s4_rows}</tbody></table></div>"
        )

    mp_phase_html = ""
    if isinstance(multiphase_summary, dict) and multiphase_summary.get("kept_series"):
        mp_rows = "".join(
            f"<tr><td>{_esc(s.get('series_description'))}</td>"
            f"<td>{_esc(s.get('contrast_phase'))}</td>"
            f"<td>{_esc(s.get('slice_count'))}</td>"
            f"<td>{float(s['slice_thickness_mm']):.2f} mm</td></tr>"
            if s.get("slice_thickness_mm") is not None
            else f"<tr><td>{_esc(s.get('series_description'))}</td><td>{_esc(s.get('contrast_phase'))}</td><td>{_esc(s.get('slice_count'))}</td><td>—</td></tr>"
            for s in multiphase_summary["kept_series"]
            if isinstance(s, dict)
        )
        mp_phase_html = (
            "<div class='section'><h3>Multi-Series CT Phase Inventory</h3>"
            f"<table><thead><tr><th>Series</th><th>Classified Phase</th><th>Slices</th><th>Thickness</th></tr></thead><tbody>{mp_rows}</tbody></table></div>"
        )

    # Coverage & Assessment Limitations (`UNABLE_TO_ASSESS`) section grouped by region & reason_code
    unable_html = ""
    if unable_list:
        grouped_uta: Dict[str, List[Dict[str, Any]]] = {}
        for u in unable_list:
            ud = u.to_dict() if hasattr(u, "to_dict") else (u if isinstance(u, dict) else {})
            if not ud:
                continue
            r_key = str(ud.get("region") or "unspecified").strip()
            grouped_uta.setdefault(r_key, []).append(ud)
        uta_rows: List[str] = []
        for r_key, items in grouped_uta.items():
            for ud in items:
                aff = ", ".join(str(x) for x in (ud.get("affected_findings") or [])) or "—"
                mit = str(ud.get("mitigation_note") or "—")
                uta_rows.append(
                    f"<tr><td><strong>{_esc(r_key.replace('_', ' ').title())}</strong></td>"
                    f"<td><span class='badge-amber'>{_esc(ud.get('reason_code', 'UNABLE_TO_ASSESS'))}</span></td>"
                    f"<td>{_esc(ud.get('detail', ''))}</td>"
                    f"<td>{_esc(aff)}</td>"
                    f"<td>{_esc(mit)}</td></tr>"
                )
        if uta_rows:
            unable_html = f"""
            <div class="section unable-box">
              <h3>Coverage &amp; Assessment Limitations (UNABLE_TO_ASSESS)</h3>
              <table>
                <thead><tr><th>Anatomical Region</th><th>Reason Code</th><th>Clinical Limitation</th><th>Affected Findings</th><th>Mitigation</th></tr></thead>
                <tbody>{''.join(uta_rows)}</tbody>
              </table>
            </div>
            """

    # Inline Evidence Provenance rendering for Findings & Impression
    findings_rendered_parts: List[str] = []
    if ev_sentences:
        for es in ev_sentences:
            if isinstance(es, dict) and es.get("section") == "findings" and not es.get("quarantined"):
                t_txt = str(es.get("text") or "")
                hide_badges = "malformed verifier output" in t_txt.lower()
                b_html = (
                    ""
                    if hide_badges
                    else " ".join(
                        _render_evidence_badge_html(ev, cal_by_id, gallery_ids)
                        for ev in (es.get("evidence_links") or [])
                        if isinstance(ev, dict)
                    )
                )
                findings_rendered_parts.append(
                    f"<p style='margin:4px 0;'>{_esc(t_txt)}{(' ' + b_html) if b_html else ''}</p>"
                )
    findings_body_html = (
        "".join(findings_rendered_parts) if findings_rendered_parts else _render_markdown_to_html(findings_text)
    )

    imp_li = "".join(f"<li>{_esc(line)}{_badges_for_text(line)}</li>" for line in impressions)

    # Visually distinct Quarantine Box strictly separated from primary RSNA Findings & Impression
    quarantine_html = ""
    if unverified_notes:
        q_li = "".join(
            f"<li><strong>[{_esc(q.get('section', 'vlm'))}]</strong> {_esc(q.get('text', ''))} "
            f"<span class='q-reason'>(reason: {_esc(q.get('quarantine_reason', 'ungrounded_claim'))})</span></li>"
            for q in unverified_notes
            if isinstance(q, dict)
        )
        quarantine_html = f"""
        <div class="section quarantine-box">
          <h3>Quarantined Unverified VLM Notes (Excluded from Primary Findings &amp; Impression)</h3>
          <p class="meta-line">The following ungrounded or artifact-linked model statements were excluded from primary diagnostic sections by the deterministic Evidence Gate and require direct source-CT inspection before any clinical consideration:</p>
          <ul style="margin:6px 0 0 18px; padding:0;">{q_li}</ul>
        </div>
        """
    elif ev_gate and int(ev_gate.get("dropped_count") or 0) > 0:
        quarantine_html = f"""
        <div class="section quarantine-box">
          <h3>Evidence Gate Strict-Drop Notice</h3>
          <p class="meta-line">Strict mode dropped <strong>{int(ev_gate['dropped_count'])}</strong> ungrounded or artifact-linked claim(s) from primary Findings and Impression.</p>
        </div>
        """

    # Clinical Context section (Sprint 5 — PII-scrubbed FHIR / labs / surgeries)
    clin_ctx = report.get("clinical_context") if isinstance(report.get("clinical_context"), dict) else {}
    clin_ctx_html = ""
    if clin_ctx and any(clin_ctx.get(k) for k in ("oncology_history", "prior_surgeries", "labs", "renal_risk_flag")):
        cc_parts: List[str] = []
        if clin_ctx.get("oncology_history"):
            cc_parts.append(f"<p class='meta-line'><strong>Oncology History:</strong> {_esc('; '.join(str(x) for x in clin_ctx['oncology_history']))}</p>")
        if clin_ctx.get("prior_surgeries"):
            sx_s = "; ".join(
                f"{s.get('procedure')} ({s.get('date') or 'date n/a'})"
                for s in clin_ctx["prior_surgeries"]
                if isinstance(s, dict)
            )
            if sx_s:
                cc_parts.append(f"<p class='meta-line'><strong>Prior Surgeries:</strong> {_esc(sx_s)}</p>")
        if isinstance(clin_ctx.get("labs"), dict) and clin_ctx["labs"]:
            lab_s = ", ".join(
                f"{k.upper()}={v.get('value')}{(' ' + str(v.get('unit'))) if v.get('unit') else ''}"
                for k, v in sorted(clin_ctx["labs"].items())
                if isinstance(v, dict)
            )
            cc_parts.append(f"<p class='meta-line'><strong>Key Labs:</strong> {_esc(lab_s)}</p>")
        if clin_ctx.get("renal_risk_flag"):
            cc_parts.append("<p class='meta-line'><span class='badge-amber'>RENAL RISK ALERT</span> Reduced eGFR / elevated creatinine detected — verify contrast safety.</p>")
        if cc_parts:
            clin_ctx_html = f"""
            <div class="section">
              <h3>Clinical Context</h3>
              {''.join(cc_parts)}
            </div>
            """

    # Longitudinal Comparison section (Sprint 5 — Prior vs. Current RECIST 1.1)
    long_blk = report.get("longitudinal_comparison") if isinstance(report.get("longitudinal_comparison"), dict) else {}
    long_html = ""
    if long_blk and (long_blk.get("deltas") or long_blk.get("status") == "UNABLE_TO_COMPARE"):
        l_mode = str(long_blk.get("mode") or "")
        l_reg = str(long_blk.get("registration_method") or "unavailable")
        l_disc = str(long_blk.get("disclosure") or "")
        l_warns = long_blk.get("warnings") or []
        l_deltas = long_blk.get("deltas") or []
        warn_html = "".join(f"<p class='meta-line'><span class='badge-amber'>WARNING</span> {_esc(w)}</p>" for w in l_warns)
        delta_rows = []
        for d in l_deltas:
            if not isinstance(d, dict):
                continue
            d_pri = f"{float(d['prior_diameter_mm']):.1f} mm" if d.get("prior_diameter_mm") is not None else "—"
            d_cur = f"{float(d['current_diameter_mm']):.1f} mm" if d.get("current_diameter_mm") is not None else "—"
            dd_parts = []
            if d.get("diameter_delta_mm") is not None:
                dd_parts.append(f"{float(d['diameter_delta_mm']):+.1f} mm")
            if d.get("diameter_delta_pct") is not None:
                dd_parts.append(f"{float(d['diameter_delta_pct']):+.1f}%")
            d_chg = " / ".join(dd_parts) or "—"
            vdt = f"{float(d['volume_doubling_time_days']):.1f} d" if d.get("volume_doubling_time_days") is not None else "—"
            delta_rows.append(
                f"<tr><td>{_esc(d.get('organ'))} ({_esc(d.get('laterality'))}) — {_esc(d.get('finding_category'))}</td>"
                f"<td><strong>{_esc(d.get('status'))}</strong></td>"
                f"<td>{_esc(d_pri)}</td>"
                f"<td>{_esc(d_cur)}</td>"
                f"<td>{_esc(d_chg)}</td>"
                f"<td>{_esc(vdt)}</td></tr>"
            )
        tbl_html = (
            f"<table><thead><tr><th>Finding</th><th>Status</th><th>Prior Diam</th><th>Current Diam</th><th>RECIST Delta</th><th>VDT</th></tr></thead>"
            f"<tbody>{''.join(delta_rows)}</tbody></table>"
            if delta_rows
            else "<p class='meta-line'>Unable to compare lesions against prior scan; see limitations above.</p>"
        )
        long_html = f"""
        <div class="section">
          <h3>Longitudinal Comparison (Prior vs. Current)</h3>
          <p class="meta-line"><strong>Mode:</strong> {_esc(l_mode)} | <strong>Method:</strong> <code>{_esc(l_reg)}</code> | <strong>Deformable:</strong> {_esc(long_blk.get('deformable_registration_used', False))}</p>
          {f"<p class='meta-line'>{_esc(l_disc)}</p>" if l_disc else ""}
          {warn_html}
          {tbl_html}
        </div>
        """

    # Radiologist Dictation Addendum section (Sprint 6 — isolated from deterministic 3D metrics)
    dict_blk = report.get("dictation_addendum") if isinstance(report.get("dictation_addendum"), dict) else {}
    dict_html = ""
    if dict_blk and (
        dict_blk.get("transcript_text")
        or dict_blk.get("numeric_mismatch_advisories")
        or dict_blk.get("status") == "UNABLE_TO_ASSESS"
    ):
        d_advs = dict_blk.get("numeric_mismatch_advisories") or []
        d_adv_html = ""
        if d_advs:
            adv_li = "".join(
                f"<li><span class='badge-amber'>NUMERIC MISMATCH</span> {_esc(a.get('advisory', ''))}</li>"
                for a in d_advs
                if isinstance(a, dict)
            )
            d_adv_html = f"<ul style='margin:6px 0 0 18px; padding:0;'>{adv_li}</ul>"
        d_text = str(dict_blk.get("transcript_text") or "").strip()
        d_body = (
            f"<p class='meta-line' style='white-space:pre-wrap;'>{_esc(d_text)}</p>"
            if d_text
            else "<p class='meta-line'><em>Dictation transcription unavailable; see Coverage &amp; Assessment Limitations above.</em></p>"
        )
        dict_html = f"""
        <div class="section" id="radiologist-dictation-addendum">
          <h3>Radiologist Dictation Addendum</h3>
          <p class="meta-line"><strong>Model:</strong> <code>{_esc(dict_blk.get('model_id') or 'google/medasr')}</code> | <strong>Status:</strong> {_esc(dict_blk.get('status') or 'COMPLETED')} | <em>Isolated from deterministic 3D measurements (no metrics overwritten).</em></p>
          {d_body}
          {d_adv_html}
        </div>
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>AI Decision-Support Radiology Draft Report</title>
<style>
  @page {{ size: A4; margin: 14mm; }}
  body {{ font-family: "Segoe UI", Arial, sans-serif; color: #0f172a; background: #ffffff; margin: 0 auto; max-width: 960px; padding: 20px; line-height: 1.5; }}
  .safety-banner {{ background: #fef3c7; border: 2px solid #d97706; color: #92400e; font-weight: 800; text-align: center; padding: 10px 14px; border-radius: 6px; font-size: 13px; letter-spacing: 0.4px; margin-bottom: 16px; }}
  .header-row {{ display: flex; justify-content: space-between; align-items: flex-start; border-bottom: 2px solid #0f766e; padding-bottom: 10px; margin-bottom: 14px; }}
  .title {{ font-size: 20px; font-weight: 800; color: #0f172a; margin: 0; }}
  .subtitle {{ font-size: 12px; color: #475569; margin-top: 4px; }}
  .badges {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .badge-emerald {{ background: #d1fae5; color: #065f46; border: 1px solid #10b981; padding: 4px 10px; border-radius: 4px; font-size: 11px; font-weight: 700; }}
  .badge-teal {{ background: #ccfbf1; color: #115e59; border: 1px solid #14b8a6; padding: 4px 10px; border-radius: 4px; font-size: 11px; font-weight: 700; }}
  .badge-amber {{ background: #fef3c7; color: #92400e; border: 1px solid #f59e0b; padding: 4px 10px; border-radius: 4px; font-size: 11px; font-weight: 700; }}
  .badge-slate {{ background: #e2e8f0; color: #334155; border: 1px solid #94a3b8; padding: 4px 10px; border-radius: 4px; font-size: 11px; font-weight: 700; }}
  .badge-red {{ background: #fee2e2; color: #991b1b; border: 1px solid #ef4444; padding: 4px 10px; border-radius: 4px; font-size: 11px; font-weight: 700; }}
  .section {{ margin-bottom: 14px; padding: 10px 14px; border: 1px solid #cbd5e1; border-radius: 6px; page-break-inside: avoid; }}
  .warn-box {{ border-color: #f59e0b; background: #fffbeb; }}
  .unable-box {{ border: 2px solid #0284c7; background: #f0f9ff; }}
  .unable-box h3 {{ color: #0369a1; }}
  .quarantine-box {{ border: 2px dashed #dc2626; background: #fef2f2; }}
  .quarantine-box h3 {{ color: #991b1b; }}
  .q-reason {{ font-size: 11px; color: #991b1b; font-style: italic; }}
  .evidence-badge {{ display: inline-block; font-size: 10px; font-weight: 700; color: #0f766e; background: #f0fdfa; border: 1px solid #5eead4; border-radius: 3px; padding: 1px 5px; margin-left: 4px; text-decoration: none; vertical-align: middle; }}
  .evidence-badge:hover {{ background: #ccfbf1; }}
  h3 {{ margin: 0 0 8px 0; font-size: 13px; text-transform: uppercase; letter-spacing: 0.6px; color: #0f766e; border-bottom: 1px solid #e2e8f0; padding-bottom: 4px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 6px 8px; text-align: left; }}
  th {{ background: #f1f5f9; font-weight: 700; }}
  .img-wrap {{ text-align: center; margin: 10px 0; }}
  .img-wrap img {{ max-width: 100%; border: 1px solid #334155; border-radius: 4px; }}
  .finding-gallery {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; margin-top: 12px; }}
  @media (max-width: 680px) {{ .finding-gallery {{ grid-template-columns: 1fr; }} }}
  .finding-card {{ border: 1px solid #cbd5e1; border-radius: 6px; padding: 8px; background: #f8fafc; text-align: center; page-break-inside: avoid; break-inside: avoid; }}
  .finding-card img {{ max-width: 100%; border: 1px solid #334155; border-radius: 4px; }}
  .caption {{ font-size: 11px; font-weight: 600; color: #334155; margin: 4px 0; line-height: 1.35; }}
  .meta-line {{ font-size: 12px; color: #334155; margin: 4px 0; }}
  .signoff-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 10px; font-size: 12px; }}
  .signoff-field {{ border-bottom: 1px solid #64748b; padding-top: 18px; color: #334155; }}
</style>
</head>
<body>
  <div class="safety-banner">{_esc(LAB_SAFETY_BANNER)}</div>
  <div class="header-row">
    <div>
      <p class="title">3D CT Quantitative Radiology Draft Report</p>
      <p class="subtitle">
        Modality: {_esc(study_meta.get('modality', 'CT'))} |
        Contrast Phase: {_esc(study_meta.get('detected_contrast_phase') or (organ_panel or {}).get('detected_contrast_phase') or 'indeterminate')} |
        Patient ID: {_esc(study_meta.get('patient_id') or 'ANONYMIZED / UNSPECIFIED')} |
        Shape: {_esc(study_meta.get('preprocessed_shape'))} |
        Spacing: {_esc(format_spacing_mm(study_meta.get('preprocessed_spacing_mm')))} |
        Timestamp (UTC): {_esc(ts_utc)}
      </p>
    </div>
    <div class="badges">
      <span class="{ev_badge_cls}">{_esc(ev_badge_txt)}</span>
      <span class="{cal_badge_cls}">{_esc(cal_badge_txt)}</span>
      <span class="{audit_badge_cls}">{_esc(audit_badge_label)}: {_esc(audit_status)}</span>
    </div>
  </div>

  <div class="section">
    <h3>Exam &amp; Technique / Clinical Indication</h3>
    <p class="meta-line"><strong>Technique:</strong> {_esc(technique_text)}</p>
    <p class="meta-line"><strong>Clinical Indication:</strong> {_esc(indication_text)}</p>
    {gt_html}
  </div>

  {clin_ctx_html}
  {unable_html}
  {long_html}

  <div class="section" id="visual-imaging-reference">
    <h3>Visual Imaging Reference</h3>
    {img_blocks or '<p class="meta-line">No slice PNGs available.</p>'}
  </div>

  <div class="section">
    <h3>3-Model Quantitative Organ Metrics</h3>
    <table>
      <thead><tr><th>Model</th><th>Prompt</th><th>Detected</th><th>Confidence</th><th>Volume</th><th>Max 3D Diameter</th></tr></thead>
      <tbody>{''.join(model_rows)}</tbody>
    </table>
  </div>

  {pathology_html}
  {stage4_html}
  {mp_phase_html}
  {organ_panel_html}
  {merlin_html}
  {disc_html}
  {systems_html}

  <div class="section">
    <h3>Findings</h3>
    {findings_body_html}
  </div>

  <div class="section">
    <h3>Impression</h3>
    <ul style="margin:4px 0 0 18px; padding:0;">{imp_li}</ul>
  </div>

  {quarantine_html}
  {differentials_html}
  {dict_html}

  <div class="section warn-box">
    <h3>Uncertainty &amp; Limitations</h3>
    <p>{_esc(uncertainty_text)}</p>
  </div>

  <div class="section">
    <h3>Consultant Radiologist Verification &amp; Sign-Off</h3>
    <p class="meta-line">Radiologist sign-off required: <strong>{_esc(report.get('radiologist_signoff_required', True))}</strong>. Verify all measurements against PACS multiplanar reconstruction prior to clinical release.</p>
    <div class="signoff-grid">
      <div class="signoff-field">Consultant Radiologist Name:</div>
      <div class="signoff-field">PMDC / Medical License No.:</div>
      <div class="signoff-field">Review Date &amp; Time:</div>
      <div class="signoff-field">Authorized Signature:</div>
    </div>
  </div>
</body>
</html>
"""


def _export_pdf_reportlab(
    pdf_path: Path,
    report: Dict[str, Any],
    measurements_payload: Dict[str, Any],
    consensus: Optional[Dict[str, Any]],
    audit_log: Optional[Dict[str, Any]],
    key_slices_png: Optional[str | Path],
    organ_panel: Optional[Dict[str, Any]] = None,
    pathology_findings: Optional[List[Dict[str, Any]]] = None,
    finding_gallery: Optional[List[Dict[str, Any]]] = None,
    multiphase_lesion_png: Optional[str | Path] = None,
    multiphase_lesion_caption: Optional[str] = None,
) -> None:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=14 * mm, rightMargin=14 * mm, topMargin=14 * mm, bottomMargin=14 * mm)
    styles = getSampleStyleSheet()
    story: List[Any] = []

    banner_tbl = Table([[Paragraph(f"<b>{html.escape(LAB_SAFETY_BANNER)}</b>", styles["Normal"])]], colWidths=[180 * mm])
    banner_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FEF3C7")),
        ("BOX", (0, 0), (-1, -1), 1.5, colors.HexColor("#D97706")),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.extend([banner_tbl, Spacer(1, 5 * mm)])

    report = report if isinstance(report, dict) else {}
    measurements_payload = measurements_payload if isinstance(measurements_payload, dict) else {}
    study_meta = measurements_payload.get("study_metadata") or {}
    m1 = measurements_payload.get("measurement") or {}
    ima = (consensus or {}).get("inter_model_agreement") or {}
    ng_pdf = (audit_log or {}).get("numeric_guard")
    ng_pdf_stat = (audit_log or {}).get("numeric_guard_status")
    if isinstance(ng_pdf, dict) or ng_pdf_stat is not None:
        pdf_badge_lbl = "Numeric Guard"
        audit_status = str(ng_pdf_stat or ("PASSED" if (ng_pdf or {}).get("numeric_guard_passed", True) else "FLAGGED")).upper()
    else:
        pdf_badge_lbl = "Critic Audit"
        audit_status = str((audit_log or {}).get("audit_status", "UNAVAILABLE"))

    story.append(Paragraph("<b>3D CT Quantitative Radiology Draft Report</b>", styles["Title"]))
    story.append(Paragraph(
        f"Modality: {html.escape(str(study_meta.get('modality', 'CT')))} | "
        f"Alignment: {html.escape(sanitize_legacy_tier_label(ima.get('overall_agreement_state', 'SINGLE_MODEL')))} | "
        f"{pdf_badge_lbl}: {html.escape(audit_status)}",
        styles["Normal"],
    ))
    story.append(Spacer(1, 4 * mm))

    if key_slices_png and Path(key_slices_png).is_file():
        story.append(RLImage(str(key_slices_png), width=175 * mm, height=58 * mm))
        story.append(Spacer(1, 3 * mm))

    if multiphase_lesion_png and Path(multiphase_lesion_png).is_file():
        if multiphase_lesion_caption:
            story.append(Paragraph(f"<b>{html.escape(multiphase_lesion_caption)}</b>", styles["Normal"]))
        story.append(RLImage(str(multiphase_lesion_png), width=175 * mm, height=62 * mm))
        story.append(Spacer(1, 3 * mm))

    valid_gallery = [
        g for g in (finding_gallery or [])
        if isinstance(g, dict) and g.get("png_path") and Path(g["png_path"]).is_file()
    ]
    if valid_gallery:
        g_tbl_rows: List[List[Any]] = []
        for idx in range(0, len(valid_gallery), 2):
            row_cells: List[Any] = []
            for item in valid_gallery[idx : idx + 2]:
                cap = html.escape(str(item.get("caption") or item.get("finding_name") or ""))
                cell_flow = [
                    RLImage(str(item["png_path"]), width=84 * mm, height=46 * mm),
                    Paragraph(f"<font size=7>{cap}</font>", styles["Normal"]),
                ]
                row_cells.append(cell_flow)
            if len(row_cells) == 1:
                row_cells.append(Paragraph("", styles["Normal"]))
            g_tbl_rows.append(row_cells)
        gtbl = Table(g_tbl_rows, colWidths=[88 * mm, 88 * mm])
        gtbl.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]))
        story.extend([Paragraph("<b>Per-Finding Key-Slice Gallery:</b>", styles["Normal"]), Spacer(1, 1.5 * mm), gtbl, Spacer(1, 4 * mm)])

    if m1:
        tbl_data = [
            ["Model", "Prompt", "Detected", "Confidence", "Volume (cc)", "Max 3D Diam (mm)"],
            [
                str(m1.get("model_name", "nnU-Net v2 / TotalSegmentator")),
                str(m1.get("prompt", "")),
                str(m1.get("detected", False)),
                _fmt_confidence_pct(m1.get("mean_probability_pct")),
                f"{_safe_float(m1.get('volume_cc')):.2f}",
                f"{_safe_float(m1.get('max_diameter_mm')):.2f}",
            ],
        ]
        m2_block = measurements_payload.get("model2_nnunet_baseline") or {}
        m2 = m2_block.get("measurement")
        if isinstance(m2, dict):
            tbl_data.append([
                str(m2_block.get("model_name", "MONAI SegResNet")),
                str(m2.get("prompt", "")),
                str(m2.get("detected", False)),
                _fmt_confidence_pct(m2.get("mean_probability_pct")),
                f"{_safe_float(m2.get('volume_cc')):.2f}",
                f"{_safe_float(m2.get('max_diameter_mm')):.2f}",
            ])
        tbl = Table(tbl_data, colWidths=[45 * mm, 24 * mm, 18 * mm, 24 * mm, 30 * mm, 35 * mm])
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
        ]))
        story.extend([tbl, Spacer(1, 4 * mm)])

    p_rows = pathology_findings or report.get("pathology_findings") or []
    if p_rows:
        ptbl_data = [["Finding", "Location", "Vol (cc)", "Diam (mm)", "Mean HU", "Tier"]]
        for pf in p_rows:
            if not isinstance(pf, dict):
                continue
            ptbl_data.append([
                str(pf.get("prompt") or pf.get("finding_name") or pf.get("finding") or ""),
                str(pf.get("anatomical_location", "")),
                f"{pf.get('volume_cc', 0.0):.3f}" if pf.get("volume_cc") is not None else "—",
                f"{pf.get('max_3d_diameter_mm', 0.0):.1f}" if pf.get("max_3d_diameter_mm") is not None else "—",
                f"{pf.get('mean_hu')}" if pf.get("mean_hu") is not None else "—",
                sanitize_legacy_tier_label(pf.get("verifier_status") or pf.get("consensus_tier", "")),
            ])
        if len(ptbl_data) > 1:
            ptbl = Table(ptbl_data, colWidths=[30 * mm, 38 * mm, 20 * mm, 20 * mm, 20 * mm, 48 * mm])
            ptbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#FFE4E6")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ]))
            story.extend([Paragraph("<b>Detected Pathology &amp; Fluid Findings:</b>", styles["Normal"]), Spacer(1, 1.5 * mm), ptbl, Spacer(1, 4 * mm)])

    org_dict = (organ_panel or {}).get("organs", {}) if isinstance(organ_panel, dict) else {}
    if org_dict:
        otbl_data = [["Organ", "Vol (cc)", "Max 3D (mm)", "Mean HU", "Median HU"]]
        for oname, oinfo in list(org_dict.items())[:10]:
            if isinstance(oinfo, dict):
                otbl_data.append([
                    oname.replace("_", " ").title(),
                    f"{_safe_float(oinfo.get('volume_cc')):.1f}",
                    f"{_safe_float(oinfo.get('max_3d_diameter_mm')):.1f}",
                    f"{oinfo.get('mean_hu')}",
                    f"{oinfo.get('median_hu')}",
                ])
        otbl = Table(otbl_data, colWidths=[45 * mm, 32 * mm, 32 * mm, 32 * mm, 35 * mm])
        otbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#CCFBF1")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
        ]))
        story.extend([Paragraph("<b>Multi-Organ HU Biomarkers:</b>", styles["Normal"]), Spacer(1, 1.5 * mm), otbl, Spacer(1, 4 * mm)])

    for label, key in [
        ("Technique", "technique"),
        ("Clinical Indication", "clinical_indication"),
        ("Findings", "findings"),
        ("Uncertainty & Limitations", "uncertainty_and_limitations"),
    ]:
        val = report.get(key) or (report.get("exam_and_technique") if key == "technique" else "")
        formatted_val = _render_markdown_for_reportlab(str(val)) if key == "findings" else html.escape(str(val))
        story.append(Paragraph(f"<b>{label}:</b> {formatted_val}", styles["Normal"]))
        story.append(Spacer(1, 2.5 * mm))

    sys_blk = report.get("findings_by_system") or {}
    if isinstance(sys_blk, dict) and sys_blk:
        sys_txt = "<br/>".join(f"<b>{html.escape(k.replace('_', ' ').title())}:</b> {html.escape(str(v))}" for k, v in sys_blk.items() if str(v).strip())
        if sys_txt:
            story.append(Paragraph(f"<b>Findings by System:</b><br/>{sys_txt}", styles["Normal"]))
            story.append(Spacer(1, 2.5 * mm))

    imps = report.get("impression", [])
    imp_str = "<br/>".join(html.escape(str(x)) for x in imps) if isinstance(imps, list) else html.escape(str(imps))
    story.append(Paragraph(f"<b>Impression:</b><br/>{imp_str}", styles["Normal"]))
    story.append(Spacer(1, 3 * mm))

    pdf_uta = report.get("unable_to_assess") or (consensus or {}).get("unable_to_assess") or []
    if pdf_uta:
        uta_lines = [
            f"• <b>{html.escape(str(u.get('region', '')))} [{html.escape(str(u.get('reason_code', '')))}]:</b> {html.escape(str(u.get('detail', '')))}"
            for u in pdf_uta
            if isinstance(u, dict)
        ]
        if uta_lines:
            story.append(Paragraph("<b>Coverage &amp; Assessment Limitations (UNABLE_TO_ASSESS):</b><br/>" + "<br/>".join(uta_lines), styles["Normal"]))
            story.append(Spacer(1, 3 * mm))

    pdf_unv = report.get("unverified_vlm_notes") or []
    if pdf_unv:
        unv_lines = [
            f"• [{html.escape(str(q.get('section', 'vlm')))}] {html.escape(str(q.get('text', '')))} ({html.escape(str(q.get('quarantine_reason', '')))})"
            for q in pdf_unv
            if isinstance(q, dict)
        ]
        if unv_lines:
            story.append(Paragraph("<b>Quarantined Unverified VLM Notes (Excluded from Primary Report):</b><br/>" + "<br/>".join(unv_lines), styles["Normal"]))
            story.append(Spacer(1, 3 * mm))

    diff_list = report.get("differential_diagnoses") or []
    if isinstance(diff_list, list) and diff_list:
        d_lines = []
        for d in diff_list:
            if not isinstance(d, dict):
                continue
            rk = ", ".join(html.escape(str(r)) for r in (d.get("ranked_differentials") or []))
            d_lines.append(
                f"<b>{html.escape(str(d.get('primary_finding', '')))}:</b> {rk} "
                f"<i>({html.escape(str(d.get('suggested_followup', '')))})</i>"
            )
        if d_lines:
            story.append(
                Paragraph(
                    "<b>Structured Diagnostic Synthesis &amp; Differential Considerations (For Radiologist Review):</b><br/>"
                    + "<br/>".join(d_lines),
                    styles["Normal"],
                )
            )
            story.append(Spacer(1, 4 * mm))

    # Sprint 5/6 PDF sections: Clinical Context, Longitudinal Comparison, Radiologist Dictation Addendum
    pdf_ctx = report.get("clinical_context") if isinstance(report.get("clinical_context"), dict) else {}
    if pdf_ctx and any(pdf_ctx.get(k) for k in ("oncology_history", "prior_surgeries", "labs", "renal_risk_flag")):
        cc_bits: List[str] = []
        if pdf_ctx.get("oncology_history"):
            cc_bits.append(f"Oncology: {html.escape('; '.join(str(x) for x in pdf_ctx['oncology_history']))}")
        if pdf_ctx.get("renal_risk_flag"):
            cc_bits.append("RENAL RISK ALERT: reduced eGFR / elevated creatinine")
        if cc_bits:
            story.append(Paragraph("<b>Clinical Context:</b> " + " | ".join(cc_bits), styles["Normal"]))
            story.append(Spacer(1, 2.5 * mm))

    pdf_long = report.get("longitudinal_comparison") if isinstance(report.get("longitudinal_comparison"), dict) else {}
    if pdf_long and (pdf_long.get("deltas") or pdf_long.get("status") == "UNABLE_TO_COMPARE"):
        l_lines = [
            f"Mode: {html.escape(str(pdf_long.get('mode') or ''))} | Method: {html.escape(str(pdf_long.get('registration_method') or ''))}"
        ]
        for ld in (pdf_long.get("deltas") or [])[:10]:
            if isinstance(ld, dict):
                l_lines.append(
                    f"• {html.escape(str(ld.get('organ')))} ({html.escape(str(ld.get('laterality')))}): "
                    f"<b>{html.escape(str(ld.get('status')))}</b> "
                    f"(delta {html.escape(str(ld.get('diameter_delta_mm')))} mm / {html.escape(str(ld.get('diameter_delta_pct')))}%)"
                )
        story.append(Paragraph("<b>Longitudinal Comparison (Prior vs. Current):</b><br/>" + "<br/>".join(l_lines), styles["Normal"]))
        story.append(Spacer(1, 3 * mm))

    pdf_dict = report.get("dictation_addendum") if isinstance(report.get("dictation_addendum"), dict) else {}
    if pdf_dict and (pdf_dict.get("transcript_text") or pdf_dict.get("numeric_mismatch_advisories")):
        d_lines = [html.escape(str(pdf_dict.get("transcript_text") or ""))]
        for adv in pdf_dict.get("numeric_mismatch_advisories") or []:
            if isinstance(adv, dict):
                d_lines.append(f"• <b>NUMERIC MISMATCH:</b> {html.escape(str(adv.get('advisory') or ''))}")
        story.append(Paragraph("<b>Radiologist Dictation Addendum:</b><br/>" + "<br/>".join(d_lines), styles["Normal"]))
        story.append(Spacer(1, 3 * mm))

    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph("<b>Consultant Radiologist Sign-Off:</b> ______________________  License/PMDC No: ______________  Date: __________", styles["Normal"]))
    doc.build(story)


def export_draft_reports(
    output_dir: str | Path,
    report: Dict[str, Any],
    measurements_payload: Dict[str, Any],
    consensus: Optional[Dict[str, Any]] = None,
    audit_log: Optional[Dict[str, Any]] = None,
    key_slices_png: Optional[str | Path] = None,
    pathology_key_slices_png: Optional[str | Path] = None,
    merlin_screening: Optional[Dict[str, Any]] = None,
    organ_panel: Optional[Dict[str, Any]] = None,
    pathology_findings: Optional[List[Dict[str, Any]]] = None,
    pathology_payload: Optional[Dict[str, Any]] = None,
    stage4_classifications: Optional[Dict[str, Any]] = None,
    multiphase_summary: Optional[Dict[str, Any]] = None,
    multiphase_lesion_png: Optional[str | Path] = None,
    multiphase_lesion_caption: Optional[str] = None,
    finding_gallery: Optional[List[Dict[str, Any]]] = None,
) -> ExportedReportPaths:
    """Write `draft_report.html` and (if ReportLab or WeasyPrint is available) `draft_report.pdf`."""
    out_path = Path(output_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    html_file = out_path / "draft_report.html"
    pdf_file = out_path / "draft_report.pdf"

    html_content = build_draft_report_html(
        report=report,
        measurements_payload=measurements_payload,
        consensus=consensus,
        audit_log=audit_log,
        key_slices_png=key_slices_png,
        pathology_key_slices_png=pathology_key_slices_png,
        merlin_screening=merlin_screening,
        organ_panel=organ_panel,
        pathology_findings=pathology_findings,
        pathology_payload=pathology_payload,
        stage4_classifications=stage4_classifications,
        multiphase_summary=multiphase_summary,
        multiphase_lesion_png=multiphase_lesion_png,
        multiphase_lesion_caption=multiphase_lesion_caption,
        finding_gallery=finding_gallery,
    )
    html_file.write_text(html_content, encoding="utf-8")

    if importlib.util.find_spec("reportlab") is not None:
        try:
            _export_pdf_reportlab(
                pdf_file,
                report,
                measurements_payload,
                consensus,
                audit_log,
                key_slices_png,
                organ_panel=organ_panel,
                pathology_findings=pathology_findings,
                finding_gallery=finding_gallery,
                multiphase_lesion_png=multiphase_lesion_png,
                multiphase_lesion_caption=multiphase_lesion_caption,
            )
            return ExportedReportPaths(html_path=str(html_file), pdf_path=str(pdf_file), pdf_status="GENERATED_REPORTLAB")
        except Exception as exc:
            return ExportedReportPaths(
                html_path=str(html_file),
                pdf_path=None,
                pdf_status=f"PDF_FALLBACK_HTML_ONLY ({type(exc).__name__}: {exc})",
            )

    if importlib.util.find_spec("weasyprint") is not None:
        try:
            from weasyprint import HTML

            HTML(string=html_content).write_pdf(str(pdf_file))
            return ExportedReportPaths(html_path=str(html_file), pdf_path=str(pdf_file), pdf_status="GENERATED_WEASYPRINT")
        except Exception as exc:
            return ExportedReportPaths(
                html_path=str(html_file),
                pdf_path=None,
                pdf_status=f"PDF_FALLBACK_HTML_ONLY ({type(exc).__name__}: {exc})",
            )

    return ExportedReportPaths(
        html_path=str(html_file),
        pdf_path=None,
        pdf_status="SKIPPED_NO_PDF_ENGINE (install `reportlab` or `weasyprint` for PDF export)",
    )

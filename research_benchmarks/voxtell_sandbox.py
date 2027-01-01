"""
Isolated Research Sandbox: Text-Prompted 3D Segmentation Benchmark (VoxTell)
(`research_benchmarks/voxtell_sandbox.py`, v4.1.0 Sprint 7).

RESEARCH-ONLY / NON-COMMERCIAL SANDBOX:
  - `PRODUCTION_DISABLED = True`
  - STRICT ISOLATION: ZERO files under `pipeline/` or `config/` may import
    `research_benchmarks` or `voxtell`.
  - Evaluates text-prompted 3D masks offline using pure-Python 3D Dice,
    Average Symmetric Surface Distance (ASSD, mm), and 95th-percentile Hausdorff
    Distance (HD95, mm).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


PRODUCTION_DISABLED = True


def _dims_3d(mask: Sequence[Sequence[Sequence[int]]]) -> Tuple[int, int, int]:
    nx = len(mask)
    ny = len(mask[0]) if nx else 0
    nz = len(mask[0][0]) if ny else 0
    return nx, ny, nz


def _extract_surface_voxels(
    mask: Sequence[Sequence[Sequence[int]]],
) -> List[Tuple[int, int, int]]:
    """Extract 6-connected foreground boundary voxels from a 3D binary list mask."""
    nx, ny, nz = _dims_3d(mask)
    surface: List[Tuple[int, int, int]] = []
    neighbors = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    for x in range(nx):
        for y in range(ny):
            for z in range(nz):
                if not mask[x][y][z]:
                    continue
                is_boundary = False
                for dx, dy, dz in neighbors:
                    xx, yy, zz = x + dx, y + dy, z + dz
                    if xx < 0 or xx >= nx or yy < 0 or yy >= ny or zz < 0 or zz >= nz:
                        is_boundary = True
                        break
                    if not mask[xx][yy][zz]:
                        is_boundary = True
                        break
                if is_boundary:
                    surface.append((x, y, z))
    return surface


def compute_binary_dice_3d(
    pred_mask: Sequence[Sequence[Sequence[int]]],
    gt_mask: Sequence[Sequence[Sequence[int]]],
) -> float:
    """Compute exact 3D binary Dice similarity coefficient."""
    px, py, pz = _dims_3d(pred_mask)
    gx, gy, gz = _dims_3d(gt_mask)
    if (px, py, pz) != (gx, gy, gz):
        raise ValueError(f"Mask shape mismatch: {(px, py, pz)} != {(gx, gy, gz)}.")
    inter = 0
    p_sum = 0
    g_sum = 0
    for x in range(px):
        for y in range(py):
            for z in range(pz):
                pv = 1 if pred_mask[x][y][z] else 0
                gv = 1 if gt_mask[x][y][z] else 0
                p_sum += pv
                g_sum += gv
                if pv and gv:
                    inter += 1
    if p_sum == 0 and g_sum == 0:
        return 1.0
    if p_sum + g_sum == 0:
        return 0.0
    return round((2.0 * inter) / (p_sum + g_sum), 6)


def _min_euclidean_distances(
    src_pts: Sequence[Tuple[int, int, int]],
    dst_pts: Sequence[Tuple[int, int, int]],
    spacing_mm: Tuple[float, float, float],
) -> List[float]:
    sx, sy, sz = spacing_mm
    dists: List[float] = []
    for x1, y1, z1 in src_pts:
        best_sq = math.inf
        for x2, y2, z2 in dst_pts:
            dx = (x1 - x2) * sx
            dy = (y1 - y2) * sy
            dz = (z1 - z2) * sz
            sq = dx * dx + dy * dy + dz * dz
            if sq < best_sq:
                best_sq = sq
        dists.append(math.sqrt(best_sq))
    return dists


def compute_surface_distance_metrics_3d(
    pred_mask: Sequence[Sequence[Sequence[int]]],
    gt_mask: Sequence[Sequence[Sequence[int]]],
    spacing_mm: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Dict[str, Optional[float]]:
    """Compute Average Symmetric Surface Distance (ASSD) and HD95 in mm."""
    p_surf = _extract_surface_voxels(pred_mask)
    g_surf = _extract_surface_voxels(gt_mask)
    if not p_surf and not g_surf:
        return {"assd_mm": 0.0, "hd95_mm": 0.0}
    if not p_surf or not g_surf:
        return {"assd_mm": None, "hd95_mm": None}

    d_pg = _min_euclidean_distances(p_surf, g_surf, spacing_mm)
    d_gp = _min_euclidean_distances(g_surf, p_surf, spacing_mm)
    all_d = sorted(d_pg + d_gp)
    assd = sum(all_d) / len(all_d)
    idx95 = max(0, min(len(all_d) - 1, math.ceil(0.95 * len(all_d)) - 1))
    hd95 = all_d[idx95]
    return {
        "assd_mm": round(assd, 4),
        "hd95_mm": round(hd95, 4),
    }


def _make_sphere_mask(
    shape: Tuple[int, int, int],
    center: Tuple[float, float, float],
    radius: float,
) -> List[List[List[int]]]:
    nx, ny, nz = shape
    cx, cy, cz = center
    r2 = radius * radius
    out: List[List[List[int]]] = []
    for x in range(nx):
        plane: List[List[int]] = []
        for y in range(ny):
            row: List[int] = []
            for z in range(nz):
                d2 = (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2
                row.append(1 if d2 <= r2 else 0)
            plane.append(row)
        out.append(plane)
    return out


class VoxTellResearchBenchmark:
    """Isolated offline benchmark wrapper for VoxTell text-prompted 3D segmentation."""

    def __init__(self) -> None:
        self.production_disabled = PRODUCTION_DISABLED

    def _load_voxtell_lazy(self) -> Any:
        try:
            import voxtell  # type: ignore  # lazy research-only import

            return voxtell
        except ImportError as exc:
            raise ImportError(
                "Optional research package 'voxtell' is not installed. "
                "Use `--dry-run` for offline CPU benchmark verification."
            ) from exc

    def run_dry_run_evaluation(
        self,
        output_json: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """Run synthetic 3D prompt benchmark (Dice, ASSD, HD95) purely on CPU."""
        cases = [
            {
                "prompt": "right hepatic lobe lesion",
                "gt": _make_sphere_mask((16, 16, 16), (8, 8, 8), 3.0),
                "pred": _make_sphere_mask((16, 16, 16), (8, 8, 8), 3.0),
                "spacing_mm": (1.0, 1.0, 1.0),
            },
            {
                "prompt": "pulmonary nodule",
                "gt": _make_sphere_mask((16, 16, 16), (7, 7, 7), 2.5),
                "pred": _make_sphere_mask((16, 16, 16), (8, 7, 7), 2.5),
                "spacing_mm": (1.0, 1.0, 1.0),
            },
            {
                "prompt": "pleural effusion",
                "gt": _make_sphere_mask((16, 16, 16), (9, 8, 8), 3.2),
                "pred": _make_sphere_mask((16, 16, 16), (9, 8, 9), 3.0),
                "spacing_mm": (1.0, 1.0, 1.5),
            },
        ]
        results: List[Dict[str, Any]] = []
        for c in cases:
            dice = compute_binary_dice_3d(c["pred"], c["gt"])
            sd = compute_surface_distance_metrics_3d(c["pred"], c["gt"], spacing_mm=c["spacing_mm"])
            results.append({
                "prompt": c["prompt"],
                "dice_3d": dice,
                "assd_mm": sd["assd_mm"],
                "hd95_mm": sd["hd95_mm"],
                "spacing_mm": list(c["spacing_mm"]),
            })

        mean_dice = round(sum(r["dice_3d"] for r in results) / len(results), 6)
        report = {
            "schema_version": "4.1.0",
            "sandbox_only": True,
            "production_disabled": PRODUCTION_DISABLED,
            "research_non_commercial_notice": (
                "VoxTell sandbox is strictly isolated under research_benchmarks/ for offline "
                "research evaluation only and MUST NOT be imported by pipeline/ or config/."
            ),
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "mean_dice_3d": mean_dice,
            "cases": results,
        }
        if output_json is not None:
            p = Path(output_json)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Isolated VoxTell research-only 3D segmentation sandbox.")
    p.add_argument("--dry-run", action="store_true", help="Run offline synthetic CPU benchmark.")
    p.add_argument("--output-json", default=None, help="Optional output path for JSON benchmark summary.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    bench = VoxTellResearchBenchmark()
    if args.dry_run:
        report = bench.run_dry_run_evaluation(output_json=args.output_json)
        print(
            f"[VOXTELL_SANDBOX] cases={len(report['cases'])} | "
            f"mean_dice_3d={report['mean_dice_3d']:.4f} | production_disabled={report['production_disabled']}"
        )
        return 0
    print("Specify --dry-run (live VoxTell evaluation requires optional research package 'voxtell').", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())

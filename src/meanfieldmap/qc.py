"""QC metrics TSV, multi-panel diagnostic figures, and self-contained HTML report."""

from __future__ import annotations

import base64
import csv
import html
import math
from pathlib import Path
import shlex

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from meanfieldmap import __version__
from meanfieldmap.averaging import AveragingResult, ResampledRunCache
from meanfieldmap.models import (
    DiscoveryResult,
    PipelineConfig,
    RunMetrics,
    normalize_entity_label,
)

_TSV_COLUMNS: tuple[str, ...] = (
    "session",
    "run",
    "filename",
    "delta_te_s",
    "mag_corr",
    "mag_z",
    "phase_rmse_rad",
    "phase_z",
    "global_phase_offset_rad",
    "fov_overlap",
    "status",
    "reason",
)

_INCLUDED_COLOR = "#16a34a"
_REJECTED_COLOR = "#dc2626"
_MASK_CONTOUR_COLOR = "#00e5ff"


def _sanitize_tsv_text(value: str | None, empty_fallback: str = "n/a") -> str:
    """Normalize text for single-line TSV cells without embedded tabs or newlines."""
    if value is None:
        return empty_fallback
    cleaned = value.replace("\t", " ").replace("\r", " ").replace("\n", " ").strip()
    return cleaned if cleaned else empty_fallback


def _format_metric_float(value: float | None, fmt: str = ".6g") -> str:
    """Format finite floats cleanly and render missing/NaN values as 'n/a'."""
    if value is None:
        return "n/a"
    val = float(value)
    if not math.isfinite(val):
        return "n/a"
    if val == 0.0:
        val = 0.0
    return format(val, fmt)


def _short_run_label(metric: RunMetrics) -> str:
    """Build a concise per-run display label for plots and montage titles."""
    ses_part = f"ses-{metric.session}"
    if metric.run:
        return f"{ses_part} run-{metric.run}"
    return ses_part


def _midbrain_indices(brain_mask: np.ndarray, shape: tuple[int, int, int]) -> tuple[int, int, int]:
    """Select central sagittal, coronal, and axial slice indices inside ``brain_mask``."""
    if brain_mask.any():
        coords = np.argwhere(brain_mask)
        center = np.round(np.mean(coords, axis=0)).astype(int)
        return (
            int(np.clip(center[0], 0, shape[0] - 1)),
            int(np.clip(center[1], 0, shape[1] - 1)),
            int(np.clip(center[2], 0, shape[2] - 1)),
        )
    return (shape[0] // 2, shape[1] // 2, shape[2] // 2)


def _ortho_slices(
    volume: np.ndarray, ix: int, iy: int, iz: int
) -> list[tuple[str, np.ndarray]]:
    """Extract transposed (Sagittal, Coronal, Axial) slices for ``origin='lower'`` display."""
    return [
        ("Sagittal", volume[ix, :, :].T),
        ("Coronal", volume[:, iy, :].T),
        ("Axial", volume[:, :, iz].T),
    ]


def _draw_mask_contour(ax: plt.Axes, mask_slice_t: np.ndarray) -> None:
    """Overlay a binary mask contour when the slice contains both foreground and background."""
    if mask_slice_t.any() and not mask_slice_t.all():
        ax.contour(
            mask_slice_t.astype(np.float32),
            levels=[0.5],
            colors=[_MASK_CONTOUR_COLOR],
            linewidths=1.0,
        )


def _robust_mad_scale(values: np.ndarray, floor: float = 1e-3) -> tuple[float, float]:
    """Return (median, scaled MAD with floor) matching ``outliers._modified_z_scores``."""
    med = float(np.median(values))
    mad_s = max(1.4826 * float(np.median(np.abs(values - med))), float(floor))
    return med, mad_s


def _compute_equivalent_thresholds(
    metrics: list[RunMetrics],
    phase_z_thresh: float,
    mag_z_thresh: float,
) -> tuple[float | None, float | None]:
    """Translate robust z-score cutoffs into native metric units using inlier reference runs."""
    ref_metrics = [m for m in metrics if m.status == "included"]
    if not ref_metrics:
        ref_metrics = metrics

    phase_vals = np.array(
        [m.phase_rmse_rad for m in ref_metrics if math.isfinite(m.phase_rmse_rad)],
        dtype=np.float64,
    )
    mag_vals = np.array(
        [m.mag_corr for m in ref_metrics if math.isfinite(m.mag_corr)],
        dtype=np.float64,
    )

    phase_thresh = None
    if phase_vals.size > 0:
        p_med, p_mad = _robust_mad_scale(phase_vals)
        phase_thresh = p_med + float(phase_z_thresh) * p_mad

    mag_z_equiv = None
    if mag_vals.size > 0:
        m_med, m_mad = _robust_mad_scale(mag_vals)
        mag_z_equiv = m_med - float(mag_z_thresh) * m_mad

    return phase_thresh, mag_z_equiv


def _axes_size_points(ax: plt.Axes) -> tuple[float, float]:
    """Estimate axes width and height in points, accounting for nested SubFigures."""
    pos = ax.get_position()
    w_frac = float(pos.width)
    h_frac = float(pos.height)
    fig = ax.get_figure()
    while fig is not None and isinstance(fig, matplotlib.figure.SubFigure):
        sub_bbox = fig.bbox_relative
        w_frac *= float(sub_bbox.width)
        h_frac *= float(sub_bbox.height)
        fig = fig.get_figure()
    if fig is not None:
        w_pt = w_frac * float(fig.get_figwidth()) * 72.0
        h_pt = h_frac * float(fig.get_figheight()) * 72.0
        return max(w_pt, 120.0), max(h_pt, 90.0)
    return 260.0, 180.0


def _select_diagnostic_ticks(n_runs: int, metrics: list[RunMetrics]) -> list[int]:
    """Select well-spaced x-axis tick indices without allowing adjacent outliers to collide."""
    if n_runs <= 12:
        return list(range(n_runs))

    step = max(2, math.ceil(n_runs / 10))
    min_spacing = max(2, math.ceil(n_runs / 12))
    selected: list[int] = []

    def _can_add(idx: int) -> bool:
        return all(abs(idx - existing) >= min_spacing for existing in selected)

    for idx, metric in enumerate(metrics):
        if metric.status != "included" and _can_add(idx):
            selected.append(idx)

    for idx in range(0, n_runs, step):
        if _can_add(idx):
            selected.append(idx)

    return sorted(selected)


def _place_outlier_annotations(
    ax: plt.Axes,
    out_x: list[float],
    out_y: list[float],
    out_labels: list[str],
) -> None:
    """Place non-overlapping outlier labels inside the plotted range, staggering close runs."""
    x_lo, x_hi = ax.get_xlim()
    y_lo, y_hi = ax.get_ylim()
    x_span = max(float(x_hi - x_lo), 1e-9)
    y_span = max(float(y_hi - y_lo), 1e-9)
    ax_w_pt, ax_h_pt = _axes_size_points(ax)

    points = []
    for x_val, y_val, lbl in zip(out_x, out_y, out_labels):
        px = ((float(x_val) - x_lo) / x_span) * ax_w_pt
        py = ((float(y_val) - y_lo) / y_span) * ax_h_pt
        y_frac = (float(y_val) - y_lo) / y_span
        in_upper = y_frac > 0.65
        points.append((float(x_val), float(y_val), lbl, px, py, in_upper))

    # Place upper markers highest-first (stacking downward) and lower markers lowest-first
    # (stacking upward) so staggered leader arrows do not cross each other.
    upper_pts = sorted((p for p in points if p[5]), key=lambda p: (-p[1], p[0]))
    lower_pts = sorted((p for p in points if not p[5]), key=lambda p: (p[1], p[0]))
    ordered_pts = upper_pts + lower_pts
    all_marker_pts = [(p[3], p[4]) for p in points]

    placed_boxes: list[tuple[float, float, float, float]] = []
    pad_x = 3.0
    pad_y = 2.5
    lbl_h = 10.5

    for x_val, y_val, lbl, px, py, in_upper in ordered_pts:
        lbl_w = max(24.0, len(lbl) * 4.8)

        if px - 0.5 * lbl_w < 3.0:
            ha = "left"
            base_dx = 4.0
        elif px + 0.5 * lbl_w > ax_w_pt - 3.0:
            ha = "right"
            base_dx = -4.0
        else:
            ha = "center"
            base_dx = 0.0

        def _box_for(dx: float, dy: float, va: str) -> tuple[float, float, float, float]:
            if ha == "left":
                bx0 = px + dx
            elif ha == "right":
                bx0 = px + dx - lbl_w
            else:
                bx0 = px + dx - 0.5 * lbl_w
            bx1 = bx0 + lbl_w
            by1 = py + dy if va == "top" else py + dy + lbl_h
            by0 = by1 - lbl_h
            return bx0, bx1, by0, by1

        def _candidates() -> list[tuple[float, float, str, int]]:
            dirs = (
                [("top", -10.0, -15.0, 8), ("bottom", 8.0, 15.0, 6)]
                if in_upper
                else [("bottom", 8.0, 15.0, 8), ("top", -10.0, -15.0, 6)]
            )
            cands: list[tuple[float, float, str, int]] = []
            for va, start_dy, step_dy, max_tiers in dirs:
                for tier in range(max_tiers):
                    dy = start_dy + tier * step_dy
                    if tier == 0:
                        dx_opts = [base_dx]
                    elif ha == "left":
                        dx_opts = [base_dx + min(tier * 6.0, 24.0)]
                    elif ha == "right":
                        dx_opts = [base_dx - min(tier * 6.0, 24.0)]
                    else:
                        sign = 1.0 if tier % 2 == 1 else -1.0
                        mag = min(8.0 + 6.0 * ((tier - 1) // 2), 24.0)
                        dx_opts = [base_dx + sign * mag, base_dx - sign * mag, base_dx]
                    for dx in dx_opts:
                        cands.append((dx, dy, va, tier))
            return cands

        chosen: tuple[float, float, str, int] | None = None
        for dx, dy, va, tier in _candidates():
            bx0, bx1, by0, by1 = _box_for(dx, dy, va)
            if bx0 < 1.5 or bx1 > ax_w_pt - 1.5 or by0 < 4.0 or by1 > ax_h_pt - 4.0:
                continue
            overlaps_label = any(
                bx0 - pad_x < px1 and bx1 + pad_x > px0 and by0 - pad_y < py1 and by1 + pad_y > py0
                for px0, px1, py0, py1 in placed_boxes
            )
            if overlaps_label:
                continue
            overlaps_marker = any(
                bx0 - 2.0 < mx + 3.5 and bx1 + 2.0 > mx - 3.5 and by0 - 1.5 < my + 3.5 and by1 + 1.5 > my - 3.5
                for mx, my in all_marker_pts
            )
            if overlaps_marker:
                continue
            chosen = (dx, dy, va, tier)
            placed_boxes.append((bx0, bx1, by0, by1))
            break

        if chosen is None:
            # Fallback if plot is extremely crowded: still obey upper->below / lower->above rule.
            tier_fb = len(placed_boxes) % 4
            va_fb = "top" if in_upper else "bottom"
            dy_fb = (-10.0 - 14.0 * tier_fb) if in_upper else (8.0 + 14.0 * tier_fb)
            chosen = (base_dx, dy_fb, va_fb, tier_fb)
            placed_boxes.append(_box_for(base_dx, dy_fb, va_fb))

        dx_final, dy_final, va_final, tier_final = chosen
        arrowprops = (
            dict(
                arrowstyle="-",
                color=_REJECTED_COLOR,
                lw=0.7,
                alpha=0.55,
                shrinkA=0,
                shrinkB=3,
            )
            if tier_final > 0
            else None
        )
        ax.annotate(
            lbl,
            (x_val, y_val),
            textcoords="offset points",
            xytext=(dx_final, dy_final),
            ha=ha,
            va=va_final,
            fontsize=6.8,
            color=_REJECTED_COLOR,
            fontweight="bold",
            arrowprops=arrowprops,
            zorder=5,
        )


def _plot_diagnostic_panel(
    ax: plt.Axes,
    metrics: list[RunMetrics],
    values: list[float],
    ylabel: str,
    title: str,
    thresholds: list[tuple[float, str, str]],
    ylim: tuple[float, float] | None = None,
) -> None:
    """Plot a per-run QC diagnostic scatter series with threshold lines and outlier labels."""
    n_runs = len(metrics)
    labels = [_short_run_label(m) for m in metrics]

    inc_x: list[float] = []
    inc_y: list[float] = []
    out_x: list[float] = []
    out_y: list[float] = []
    out_labels: list[str] = []

    for idx, (metric, val) in enumerate(zip(metrics, values)):
        if not math.isfinite(val):
            continue
        if metric.status == "included":
            inc_x.append(float(idx))
            inc_y.append(float(val))
        else:
            out_x.append(float(idx))
            out_y.append(float(val))
            out_labels.append(labels[idx])

    if inc_x:
        ax.scatter(
            inc_x,
            inc_y,
            color=_INCLUDED_COLOR,
            marker="o",
            s=42,
            zorder=3,
            label="Included",
        )
    if out_x:
        ax.scatter(
            out_x,
            out_y,
            color=_REJECTED_COLOR,
            marker="X",
            s=64,
            zorder=4,
            label="Outlier",
        )

    for thresh_val, thresh_color, thresh_label in thresholds:
        if math.isfinite(thresh_val):
            ax.axhline(
                thresh_val,
                linestyle="--",
                linewidth=1.2,
                color=thresh_color,
                alpha=0.85,
                label=thresh_label,
                zorder=2,
            )

    ax.set_title(title, fontsize=10, fontweight="bold", pad=10)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    if n_runs > 0:
        ax.set_xlim(-0.6, n_runs - 0.4)
        tick_indices = _select_diagnostic_ticks(n_runs, metrics)
        ax.set_xticks(tick_indices)
        tick_text = [
            f"{labels[i]}*" if metrics[i].status == "excluded" else labels[i]
            for i in tick_indices
        ]
        ax.set_xticklabels(
            tick_text,
            rotation=40 if n_runs > 4 else 20,
            ha="right",
            fontsize=7.5,
        )

    if ylim is not None:
        ax.set_ylim(*ylim)
    else:
        ax.margins(y=0.14)

    y_lo, y_hi = ax.get_ylim()
    if not math.isfinite(y_lo) or not math.isfinite(y_hi) or y_hi <= y_lo:
        ax.set_ylim(0.0, 1.0)

    if out_x:
        _place_outlier_annotations(ax, out_x, out_y, out_labels)

    ax.legend(loc="best", fontsize=7.5, framealpha=0.88)


def _style_montage_axis(ax: plt.Axes, border_color: str) -> None:
    """Apply clean border styling and remove ticks for montage thumbnail axes."""
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(border_color)
        spine.set_linewidth(2.4)


def _draw_excluded_placeholder(ax: plt.Axes, subtitle: str) -> None:
    """Render a placeholder tile for a manually excluded run absent from ResampledRunCache."""
    ax.set_facecolor("#fef2f2")
    ax.text(
        0.5,
        0.5,
        f"Excluded\n(not resampled)\n{subtitle}",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=7.5,
        color="#991b1b",
        fontweight="bold",
    )
    _style_montage_axis(ax, _REJECTED_COLOR)


def _encode_png_base64(png_path: Path) -> str:
    """Read a PNG file from disk and return its base64 UTF-8 string."""
    return base64.b64encode(Path(png_path).read_bytes()).decode("ascii")


def write_qc_metrics_tsv(
    qc_dir: Path,
    subject: str,
    session_label: str,
    metrics: list[RunMetrics],
) -> Path:
    """Write the per-run QC metrics TSV with the exact 12 Spec §5.6 columns."""
    norm_subject = normalize_entity_label(subject, "sub")
    norm_session = normalize_entity_label(session_label, "ses")

    out_dir = Path(qc_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tsv_path = out_dir / f"sub-{norm_subject}_ses-{norm_session}_desc-qc_metrics.tsv"

    with tsv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(_TSV_COLUMNS)
        for m in metrics:
            writer.writerow(
                [
                    _sanitize_tsv_text(m.session),
                    _sanitize_tsv_text(m.run),
                    _sanitize_tsv_text(m.filename),
                    _format_metric_float(m.delta_te_s),
                    _format_metric_float(m.mag_corr),
                    _format_metric_float(m.mag_z),
                    _format_metric_float(m.phase_rmse_rad),
                    _format_metric_float(m.phase_z),
                    _format_metric_float(m.global_phase_offset_rad),
                    _format_metric_float(m.fov_overlap),
                    _sanitize_tsv_text(m.status),
                    _sanitize_tsv_text(m.reason),
                ]
            )

    return tsv_path


def generate_qc_figures(
    qc_dir: Path,
    subject: str,
    session_label: str,
    avg: AveragingResult,
    brain_mask: np.ndarray,
    metrics: list[RunMetrics],
    cache: ResampledRunCache,
    phase_offsets: dict[str, float],
    phase_z_thresh: float,
    mag_z_thresh: float,
    min_mag_corr: float,
    min_fov_overlap: float,
) -> tuple[Path, Path]:
    """Generate the multi-panel QC report PNG and per-run aligned thumbnail montage PNG."""
    norm_subject = normalize_entity_label(subject, "sub")
    norm_session = normalize_entity_label(session_label, "ses")

    out_dir = Path(qc_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    qc_figure_path = out_dir / f"sub-{norm_subject}_ses-{norm_session}_desc-qc_report.png"
    montage_figure_path = out_dir / f"sub-{norm_subject}_ses-{norm_session}_desc-qc_montage.png"

    mask = np.asarray(brain_mask, dtype=bool)
    shape = avg.mean_mag1.shape
    if mask.shape != shape:
        raise ValueError(
            f"brain_mask shape {mask.shape} does not match mean_mag1 shape {shape}"
        )
    ix, iy, iz = _midbrain_indices(mask, shape)

    # 1. Multi-panel QC report figure
    fig = plt.figure(figsize=(15.5, 11.5), dpi=150, layout="constrained")
    try:
        fig.suptitle(
            f"meanfieldmap QC — sub-{norm_subject} ses-{norm_session}",
            fontsize=13,
            fontweight="bold",
        )
        row_subfigs = fig.subfigures(3, 1, height_ratios=[1.0, 1.0, 1.05])

        mag_ref = avg.mean_mag1[avg.valid_mask] if avg.valid_mask.any() else avg.mean_mag1
        mag_vmax = float(np.percentile(mag_ref, 99.0)) if mag_ref.size > 0 else 1.0
        if not math.isfinite(mag_vmax) or mag_vmax <= 0.0:
            mag_vmax = 1.0

        mask_slices = _ortho_slices(mask, ix, iy, iz)
        mag_slices = _ortho_slices(avg.mean_mag1, ix, iy, iz)
        row1_axes = row_subfigs[0].subplots(1, 3)
        for ax, (plane, mag_sl), (_, mask_sl) in zip(row1_axes, mag_slices, mask_slices):
            ax.imshow(mag_sl, origin="lower", cmap="gray", vmin=0.0, vmax=mag_vmax, aspect="equal")
            _draw_mask_contour(ax, mask_sl)
            ax.set_title(f"Mean magnitude1 ({plane}) + mask", fontsize=9.5, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

        row2_subfigs = row_subfigs[1].subfigures(1, 2, width_ratios=[3.25, 1.2])
        phase_axes = list(row2_subfigs[0].subplots(1, 3))
        masked_phase = np.ma.masked_where(~avg.valid_mask, avg.mean_phase_rad)
        phase_slices = _ortho_slices(masked_phase, ix, iy, iz)
        phase_im = None
        for ax, (plane, ph_sl), (_, mask_sl) in zip(phase_axes, phase_slices, mask_slices):
            ax.set_facecolor("#111827")
            phase_im = ax.imshow(
                ph_sl,
                origin="lower",
                cmap="twilight",
                vmin=-np.pi,
                vmax=np.pi,
                aspect="equal",
            )
            _draw_mask_contour(ax, mask_sl)
            ax.set_title(f"Mean phasediff ({plane})", fontsize=9.5, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

        if phase_im is not None:
            cbar_ph = row2_subfigs[0].colorbar(
                phase_im,
                ax=phase_axes,
                fraction=0.025,
                pad=0.02,
                ticks=[-np.pi, 0.0, np.pi],
            )
            cbar_ph.ax.set_yticklabels(["-π", "0", "+π"], fontsize=8)
            cbar_ph.set_label("Phase (rad)", fontsize=8.5)

        cov_ax = row2_subfigs[1].subplots(1, 1)
        cov_vmax = max(float(np.max(avg.coverage_weight)), 1.0)
        cov_im = cov_ax.imshow(
            avg.coverage_weight[:, :, iz].T,
            origin="lower",
            cmap="viridis",
            vmin=0.0,
            vmax=cov_vmax,
            aspect="equal",
        )
        _draw_mask_contour(cov_ax, mask[:, :, iz].T)
        cov_ax.set_title("Inlier coverage W(x) (Axial)", fontsize=9.5, fontweight="bold")
        cov_ax.set_xticks([])
        cov_ax.set_yticks([])
        cbar_cov = row2_subfigs[1].colorbar(cov_im, ax=cov_ax, fraction=0.046, pad=0.04)
        cbar_cov.set_label("Weight sum", fontsize=8.5)

        phase_rmse_thresh, mag_z_equiv = _compute_equivalent_thresholds(
            metrics, phase_z_thresh, mag_z_thresh
        )
        ax_p, ax_m, ax_f = row_subfigs[2].subplots(1, 3)
        _plot_diagnostic_panel(
            ax_p,
            metrics,
            [m.phase_rmse_rad for m in metrics],
            ylabel="Weighted RMSE (rad)",
            title="Phase Residual vs Consensus",
            thresholds=(
                [(phase_rmse_thresh, _REJECTED_COLOR, f"z = +{phase_z_thresh:.1f} ({phase_rmse_thresh:.3f})")]
                if phase_rmse_thresh is not None
                else []
            ),
        )

        mag_thresholds: list[tuple[float, str, str]] = [
            (min_mag_corr, _REJECTED_COLOR, f"min = {min_mag_corr:.2f}")
        ]
        if mag_z_equiv is not None and -1.0 <= mag_z_equiv <= 1.0:
            mag_thresholds.append(
                (mag_z_equiv, "#d97706", f"z = -{mag_z_thresh:.1f} ({mag_z_equiv:.3f})")
            )
        finite_corrs = [m.mag_corr for m in metrics if math.isfinite(m.mag_corr)]
        mag_ymin = min(0.0, min(finite_corrs) - 0.1) if finite_corrs else 0.0
        mag_ymin = max(-1.05, mag_ymin)
        _plot_diagnostic_panel(
            ax_m,
            metrics,
            [m.mag_corr for m in metrics],
            ylabel="Pearson r",
            title="Magnitude1 Correlation vs Consensus",
            thresholds=mag_thresholds,
            ylim=(mag_ymin, 1.08),
        )

        _plot_diagnostic_panel(
            ax_f,
            metrics,
            [m.fov_overlap for m in metrics],
            ylabel="Fraction",
            title="Brain Mask FOV Overlap",
            thresholds=[(min_fov_overlap, _REJECTED_COLOR, f"min = {min_fov_overlap:.2f}")],
            ylim=(0.0, 1.08),
        )

        fig.savefig(qc_figure_path, dpi=150)
    finally:
        plt.close(fig)

    # 2. Per-run aligned axial thumbnail montage
    n_runs = len(metrics)
    pairs_per_row = min(max(1, n_runs), 4)
    n_rows = max(1, math.ceil(n_runs / pairs_per_row))
    cached_ids = set(cache.run_ids)
    cache_iz = int(np.clip(iz, 0, cache.target_shape[2] - 1))

    mfig = plt.figure(
        figsize=(pairs_per_row * 4.5, max(3.0, n_rows * 2.5)),
        dpi=150,
        layout="constrained",
    )
    try:
        mfig.suptitle(
            f"Per-Run Aligned Axial Montage — sub-{norm_subject} ses-{norm_session} "
            "(green: included, red: outlier/excluded)",
            fontsize=11.5,
            fontweight="bold",
        )
        mgs = mfig.add_gridspec(n_rows, pairs_per_row * 2)

        if n_runs == 0:
            ax_empty = mfig.add_subplot(mgs[0, :])
            ax_empty.text(0.5, 0.5, "No runs to display", ha="center", va="center", fontsize=11)
            ax_empty.axis("off")
        else:
            for idx, metric in enumerate(metrics):
                row = idx // pairs_per_row
                pair_col = idx % pairs_per_row
                ax_mag = mfig.add_subplot(mgs[row, pair_col * 2])
                ax_ph = mfig.add_subplot(mgs[row, pair_col * 2 + 1])

                border_color = _INCLUDED_COLOR if metric.status == "included" else _REJECTED_COLOR
                run_lbl = _short_run_label(metric)

                if metric.run_id not in cached_ids:
                    _draw_excluded_placeholder(ax_mag, run_lbl)
                    _draw_excluded_placeholder(ax_ph, metric.status)
                    ax_mag.set_title(f"{run_lbl} [{metric.status}] | mag1", fontsize=8, color=border_color, fontweight="bold")
                    ax_ph.set_title("phasediff", fontsize=8, color=border_color, fontweight="bold")
                    continue

                mag1_sl = cache.load_mag1(metric.run_id)[:, :, cache_iz]
                real_vol, imag_vol = cache.load_complex(metric.run_id)
                fov_sl = cache.load_valid_fov(metric.run_id)[:, :, cache_iz]
                real_sl = real_vol[:, :, cache_iz].astype(np.float64, copy=False)
                imag_sl = imag_vol[:, :, cache_iz].astype(np.float64, copy=False)

                theta = phase_offsets.get(metric.run_id, metric.global_phase_offset_rad)
                if not math.isfinite(float(theta)):
                    theta = 0.0
                cos_t = float(np.cos(theta))
                sin_t = float(np.sin(theta))
                rot_r = real_sl * cos_t + imag_sl * sin_t
                rot_i = imag_sl * cos_t - real_sl * sin_t
                phase_sl = np.arctan2(rot_i, rot_r)
                masked_ph_sl = np.ma.masked_where((fov_sl <= 0.5) | (mag1_sl <= 0.0), phase_sl)

                pos_mag = mag1_sl[mag1_sl > 0.0]
                run_vmax = float(np.percentile(pos_mag, 99.0)) if pos_mag.size > 0 else 1.0
                if not math.isfinite(run_vmax) or run_vmax <= 0.0:
                    run_vmax = 1.0

                ax_mag.imshow(mag1_sl.T, origin="lower", cmap="gray", vmin=0.0, vmax=run_vmax, aspect="equal")
                _style_montage_axis(ax_mag, border_color)
                ax_mag.set_title(f"{run_lbl} [{metric.status}] | mag1", fontsize=8, color=border_color, fontweight="bold")

                ax_ph.set_facecolor("#111827")
                ax_ph.imshow(masked_ph_sl.T, origin="lower", cmap="twilight", vmin=-np.pi, vmax=np.pi, aspect="equal")
                _style_montage_axis(ax_ph, border_color)
                ax_ph.set_title("phasediff", fontsize=8, color=border_color, fontweight="bold")

            total_slots = n_rows * pairs_per_row
            for empty_idx in range(n_runs, total_slots):
                row = empty_idx // pairs_per_row
                pair_col = empty_idx % pairs_per_row
                for offset in (0, 1):
                    ax_blank = mfig.add_subplot(mgs[row, pair_col * 2 + offset])
                    ax_blank.axis("off")

        mfig.savefig(montage_figure_path, dpi=150)
    finally:
        plt.close(mfig)

    return qc_figure_path, montage_figure_path


def generate_html_report(
    report_path: Path,
    subject: str,
    session_label: str,
    config: PipelineConfig,
    discovery: DiscoveryResult,
    avg: AveragingResult,
    target_shape: tuple[int, int, int],
    target_voxel_sizes: tuple[float, float, float],
    native_shape: tuple[int, int, int],
    native_voxel_sizes: tuple[float, float, float],
    metrics: list[RunMetrics],
    qc_figure_path: Path,
    montage_figure_path: Path,
    bids_filter_path: Path,
    sdcflows_verified: bool | None,
) -> Path:
    """Write a self-contained HTML5 QC derivative report with inline CSS and base64 figures."""
    norm_subject = normalize_entity_label(subject, "sub")
    norm_session = normalize_entity_label(session_label, "ses")

    out_path = Path(report_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    qc_b64 = _encode_png_base64(qc_figure_path)
    montage_b64 = _encode_png_base64(montage_figure_path)

    n_included = sum(1 for m in metrics if m.status == "included")
    n_outlier = sum(1 for m in metrics if m.status == "outlier")
    n_excluded = sum(1 for m in metrics if m.status == "excluded")
    n_discovered = len(discovery.runs) + len(discovery.excluded_runs)

    if config.dry_run:
        mode_badge = '<span class="badge badge-warn">DRY RUN (no BIDS session written)</span>'
    else:
        mode_badge = '<span class="badge badge-ok">BIDS SESSION WRITTEN</span>'

    if sdcflows_verified is True:
        sdc_badge = '<span class="badge badge-ok">sdcflows Verified</span>'
        sdc_detail = "Passed (single PHASEDIFF estimator discovered)"
    elif sdcflows_verified is False:
        sdc_badge = '<span class="badge badge-err">sdcflows Verification Failed</span>'
        sdc_detail = "Failed"
    else:
        sdc_badge = '<span class="badge badge-neutral">sdcflows Not Run</span>'
        sdc_detail = "Skipped"

    if avg.mean_mag2 is not None:
        mag2_note = "<code>magnitude2</code> was averaged across all inlier runs and written."
    elif avg.mag2_omitted_reason:
        mag2_note = (
            "<code>magnitude2</code> was omitted from the final output: "
            f"{html.escape(avg.mag2_omitted_reason, quote=True)}"
        )
    else:
        mag2_note = "<code>magnitude2</code> was not present in the input runs."

    rows_html: list[str] = []
    for m in metrics:
        row_cls = f"row-{html.escape(m.status, quote=True)}"
        status_cls = (
            "pill-ok"
            if m.status == "included"
            else ("pill-err" if m.status == "outlier" else "pill-excl")
        )
        cells = [
            html.escape(m.session, quote=True),
            html.escape(m.run if m.run is not None else "n/a", quote=True),
            f"<code>{html.escape(m.filename, quote=True)}</code>",
            _format_metric_float(m.delta_te_s),
            _format_metric_float(m.mag_corr, ".4f"),
            _format_metric_float(m.mag_z, ".2f"),
            _format_metric_float(m.phase_rmse_rad, ".4f"),
            _format_metric_float(m.phase_z, ".2f"),
            _format_metric_float(m.global_phase_offset_rad, ".4f"),
            _format_metric_float(m.fov_overlap, ".4f"),
            f'<span class="pill {status_cls}">{html.escape(m.status, quote=True)}</span>',
            html.escape(m.reason if m.reason else "n/a", quote=True),
        ]
        rows_html.append(
            f'<tr class="{row_cls}">' + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"
        )

    bids_dir_cli = html.escape(shlex.quote(str(config.bids_dir)), quote=True)
    filter_path_esc = html.escape(str(bids_filter_path), quote=True)
    filter_path_cli = html.escape(shlex.quote(str(bids_filter_path)), quote=True)
    sub_esc = html.escape(norm_subject, quote=True)
    sub_cli = html.escape(shlex.quote(norm_subject), quote=True)
    ses_esc = html.escape(norm_session, quote=True)

    is_sparse_overlay = (
        config.output_dir is not None and config.output_dir.resolve() != config.bids_dir.resolve()
    )
    overlay_note = ""
    if config.dry_run:
        if is_sparse_overlay:
            out_dir_esc = html.escape(str(config.output_dir), quote=True)
            overlay_note = (
                f'<p class="note">Dry run: no BIDS session (<code>ses-{ses_esc}</code>) has been '
                f"created. Re-running without <code>--dry-run</code> will write "
                f"<code>ses-{ses_esc}</code> as a sparse overlay under "
                f"<code>{out_dir_esc}</code>; merge or symlink it into the BIDS dataset before "
                "launching fMRIPrep if fMRIPrep reads directly from the raw BIDS root.</p>"
            )
        else:
            overlay_note = (
                f'<p class="note">Dry run: no BIDS session (<code>ses-{ses_esc}</code>) has been '
                f"created. Re-running without <code>--dry-run</code> will write "
                f"<code>ses-{ses_esc}</code> into the BIDS root before launching fMRIPrep.</p>"
            )
    elif is_sparse_overlay:
        out_dir_esc = html.escape(str(config.output_dir), quote=True)
        overlay_note = (
            f'<p class="note">Note: averaged session <code>ses-{ses_esc}</code> was written as a '
            f"sparse overlay under <code>{out_dir_esc}</code>. Merge or symlink it into the BIDS "
            "dataset before launching fMRIPrep if fMRIPrep reads directly from the raw BIDS root.</p>"
        )

    filter_mode_label = "Disabled (--no-outlier-filter)" if config.no_outlier_filter else (
        f"phase_z &gt; {config.phase_z_thresh:.2f}, mag_z &lt; -{config.mag_z_thresh:.2f}, "
        f"mag_corr &lt; {config.min_mag_corr:.2f}, fov_overlap &lt; {config.min_fov_overlap:.2f}"
    )

    fmriprep_cmd = (
        f"fmriprep {bids_dir_cli} &lt;fmriprep_output_dir&gt; participant \\\n"
        f"  --participant-label {sub_cli} \\\n"
        f"  --bids-filter-file {filter_path_cli}"
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>meanfieldmap QC Report — sub-{sub_esc} ses-{ses_esc}</title>
<style>
  :root {{
    --bg: #f8fafc;
    --card: #ffffff;
    --text: #0f172a;
    --muted: #475569;
    --border: #e2e8f0;
    --ok-bg: #dcfce7;
    --ok-fg: #166534;
    --err-bg: #fee2e2;
    --err-fg: #991b1b;
    --warn-bg: #fef3c7;
    --warn-fg: #92400e;
    --excl-bg: #fff1f2;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }}
  .container {{ max-width: 1280px; margin: 0 auto; display: flex; flex-direction: column; gap: 20px; }}
  header.hero {{
    background: #0f172a;
    color: #f8fafc;
    padding: 20px 24px;
    border-radius: 10px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
  }}
  header.hero h1 {{ margin: 0; font-size: 1.45rem; }}
  header.hero .subtitle {{ margin: 4px 0 0; color: #cbd5e1; font-size: 0.92rem; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
  .badge {{
    display: inline-block;
    padding: 5px 11px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 700;
    letter-spacing: 0.02em;
  }}
  .badge-ok {{ background: var(--ok-bg); color: var(--ok-fg); }}
  .badge-warn {{ background: var(--warn-bg); color: var(--warn-fg); border: 1px solid #f59e0b; }}
  .badge-err {{ background: var(--err-bg); color: var(--err-fg); }}
  .badge-neutral {{ background: #e2e8f0; color: #334155; }}
  section.card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 20px 24px;
  }}
  section.card h2 {{
    margin: 0 0 14px;
    font-size: 1.15rem;
    border-bottom: 1px solid var(--border);
    padding-bottom: 8px;
  }}
  .grid-stats {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 12px;
  }}
  .stat-box {{
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
  }}
  .stat-label {{ font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .stat-value {{ font-size: 1.02rem; font-weight: 600; margin-top: 2px; font-variant-numeric: tabular-nums; }}
  figure {{ margin: 0; text-align: center; }}
  figure img {{ max-width: 100%; height: auto; border: 1px solid var(--border); border-radius: 6px; }}
  figcaption {{ margin-top: 8px; font-size: 0.88rem; color: var(--muted); }}
  .note {{
    margin: 12px 0 0;
    padding: 10px 12px;
    background: #f1f5f9;
    border-left: 4px solid #64748b;
    border-radius: 4px;
    font-size: 0.9rem;
  }}
  .table-wrap {{ overflow-x: auto; max-height: 520px; border: 1px solid var(--border); border-radius: 6px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; font-variant-numeric: tabular-nums; }}
  thead th {{
    position: sticky;
    top: 0;
    background: #f1f5f9;
    text-align: left;
    padding: 8px 10px;
    border-bottom: 2px solid var(--border);
    white-space: nowrap;
  }}
  tbody td {{ padding: 7px 10px; border-bottom: 1px solid var(--border); white-space: nowrap; }}
  tbody tr.row-outlier {{ background: #fef2f2; }}
  tbody tr.row-excluded {{ background: var(--excl-bg); color: #7f1d1d; }}
  .pill {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-weight: 600;
    font-size: 0.78rem;
  }}
  .pill-ok {{ background: var(--ok-bg); color: var(--ok-fg); }}
  .pill-err {{ background: var(--err-bg); color: var(--err-fg); }}
  .pill-excl {{ background: var(--warn-bg); color: var(--warn-fg); }}
  pre.snippet {{
    background: #0f172a;
    color: #e2e8f0;
    padding: 14px 16px;
    border-radius: 8px;
    overflow-x: auto;
    font-size: 0.88rem;
    margin: 10px 0 0;
  }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 0.88em; }}
</style>
</head>
<body>
<div class="container">
  <header class="hero">
    <div>
      <h1>meanfieldmap QC Report &mdash; sub-{sub_esc} ses-{ses_esc}</h1>
      <p class="subtitle">Generated by meanfieldmap v{html.escape(__version__, quote=True)}</p>
    </div>
    <div class="badges">
      {mode_badge}
      {sdc_badge}
    </div>
  </header>

  <section class="card" id="summary">
    <h2>1. Run Summary</h2>
    <div class="grid-stats">
      <div class="stat-box">
        <div class="stat-label">Runs (Discovered / In / Out / Excl)</div>
        <div class="stat-value">{n_discovered} total &middot; {n_included} included &middot; {n_outlier} outlier &middot; {n_excluded} excluded</div>
      </div>
      <div class="stat-box">
        <div class="stat-label">Native Grid &amp; Voxel Size</div>
        <div class="stat-value">{native_shape[0]}&times;{native_shape[1]}&times;{native_shape[2]} ({native_voxel_sizes[0]:.2f}&times;{native_voxel_sizes[1]:.2f}&times;{native_voxel_sizes[2]:.2f} mm)</div>
      </div>
      <div class="stat-box">
        <div class="stat-label">Target Grid &amp; Voxel Size</div>
        <div class="stat-value">{target_shape[0]}&times;{target_shape[1]}&times;{target_shape[2]} ({target_voxel_sizes[0]:.2f}&times;{target_voxel_sizes[1]:.2f}&times;{target_voxel_sizes[2]:.2f} mm)</div>
      </div>
      <div class="stat-box">
        <div class="stat-label">Echo Times &amp; &Delta;TE</div>
        <div class="stat-value">TE1={discovery.echo_time1:.6g} s, TE2={discovery.echo_time2:.6g} s, &Delta;TE={discovery.delta_te:.6g} s</div>
      </div>
      <div class="stat-box">
        <div class="stat-label">IntendedFor Targets</div>
        <div class="stat-value">{len(discovery.intended_for)} BOLD target(s)</div>
      </div>
      <div class="stat-box">
        <div class="stat-label">sdcflows Check</div>
        <div class="stat-value">{sdc_detail}</div>
      </div>
    </div>
  </section>

  <section class="card" id="mean-fieldmap">
    <h2>2. Final Mean Fieldmap Orthogonal Views &amp; Coverage</h2>
    <figure>
      <img src="data:image/png;base64,{qc_b64}" alt="Multi-panel QC report for sub-{sub_esc} ses-{ses_esc}">
      <figcaption>
        Top: orthogonal mid-brain slices of mean <code>magnitude1</code> with consensus brain mask contour.
        Middle: orthogonal slices of mean <code>phasediff</code> (rad, cyclic twilight colormap) and axial inlier coverage count <em>W(x)</em>.
        Bottom: per-run outlier diagnostics across runs.
      </figcaption>
    </figure>
    <p class="note">{mag2_note}</p>
  </section>

  <section class="card" id="outlier-diagnostics">
    <h2>3. Outlier Diagnostics &amp; Per-Run Metrics</h2>
    <p>Filter criteria: <code>{filter_mode_label}</code>. Diagnostic scatter plots are shown in the bottom row of Section 2 above.</p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>session</th>
            <th>run</th>
            <th>filename</th>
            <th>delta_te_s</th>
            <th>mag_corr</th>
            <th>mag_z</th>
            <th>phase_rmse_rad</th>
            <th>phase_z</th>
            <th>global_phase_offset_rad</th>
            <th>fov_overlap</th>
            <th>status</th>
            <th>reason</th>
          </tr>
        </thead>
        <tbody>
          {"".join(rows_html)}
        </tbody>
      </table>
    </div>
  </section>

  <section class="card" id="montage">
    <h2>4. Per-Run Aligned Thumbnail Montage</h2>
    <figure>
      <img src="data:image/png;base64,{montage_b64}" alt="Per-run aligned axial montage for sub-{sub_esc} ses-{ses_esc}">
      <figcaption>
        Central axial slices of every run's aligned <code>magnitude1</code> and phase-offset-aligned <code>phasediff</code>.
        Green border indicates <code>included</code>; red border indicates <code>outlier</code> or manually <code>excluded</code>.
      </figcaption>
    </figure>
  </section>

  <section class="card" id="fmriprep-usage">
    <h2>5. fMRIPrep Usage Snippet</h2>
    <p>Companion BIDS filter path: <code>{filter_path_esc}</code></p>
    <pre class="snippet"><code>{fmriprep_cmd}</code></pre>
    {overlay_note}
  </section>
</div>
</body>
</html>
"""
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path

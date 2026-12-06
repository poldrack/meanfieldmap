"""Dual-criterion 2-pass robust outlier detection on aligned complex fieldmaps."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from meanfieldmap.averaging import (
    ResampledRunCache,
    _fit_phase_offset,
    _pearson_corr,
    _rotate_complex,
    align_global_phase_offsets,
)
from meanfieldmap.models import FieldmapRun, RunMetrics


@dataclass(frozen=True)
class _PassEval:
    run_id: str
    mag_corr: float
    mag_z: float
    phase_rmse_rad: float
    phase_z: float
    global_phase_offset_rad: float
    fov_overlap: float


def _modified_z_scores(
    values: np.ndarray,
    floor: float = 1e-3,
    ref_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute robust modified z-scores with a positive MAD floor to prevent 0/0 or Inf."""
    arr = np.asarray(values, dtype=np.float64)
    ref = arr if ref_mask is None else arr[ref_mask]
    med = float(np.median(ref))
    mad_s = max(1.4826 * float(np.median(np.abs(ref - med))), float(floor))
    return (arr - med) / mad_s


def _evaluate_pass(
    runs: list[FieldmapRun],
    cache: ResampledRunCache,
    brain_mask: np.ndarray,
    active_ids: list[str],
) -> tuple[list[_PassEval], dict[str, float]]:
    """Evaluate leave-one-out similarity and circular phase residuals against active consensus."""
    active_offsets = align_global_phase_offsets(cache, brain_mask, active_ids=active_ids)
    active_set = set(active_ids)

    n_brain = int(brain_mask.sum())
    sum_mag1_b = np.zeros(n_brain, dtype=np.float64)
    sum_v_b = np.zeros(n_brain, dtype=np.float64)
    sum_real_b = np.zeros(n_brain, dtype=np.float64)
    sum_imag_b = np.zeros(n_brain, dtype=np.float64)

    for rid in active_ids:
        mag1_b = cache.load_mag1(rid)[brain_mask]
        real_full, imag_full = cache.load_complex(rid)
        v_b = cache.load_valid_fov(rid)[brain_mask]
        rot_r, rot_i = _rotate_complex(
            real_full[brain_mask], imag_full[brain_mask], active_offsets[rid]
        )
        sum_mag1_b += mag1_b
        sum_v_b += v_b
        sum_real_b += rot_r
        sum_imag_b += rot_i

    raw_records: list[tuple[str, float, float, float, float]] = []
    for run in runs:
        rid = run.run_id
        mag1_b = cache.load_mag1(rid)[brain_mask].astype(np.float64, copy=False)
        real_full, imag_full = cache.load_complex(rid)
        real_b = real_full[brain_mask].astype(np.float64, copy=False)
        imag_b = imag_full[brain_mask].astype(np.float64, copy=False)
        v_b = cache.load_valid_fov(rid)[brain_mask].astype(np.float64, copy=False)

        v_k_valid = v_b > 0.99
        fov_overlap = float(np.mean(v_k_valid))

        if rid in active_set:
            theta_k = active_offsets[rid]
            rot_r, rot_i = _rotate_complex(real_b, imag_b, theta_k)
            other_mag1 = sum_mag1_b - mag1_b
            other_v = sum_v_b - v_b
            other_r = sum_real_b - rot_r
            other_i = sum_imag_b - rot_i
        else:
            other_mag1 = sum_mag1_b
            other_v = sum_v_b
            other_r = sum_real_b
            other_i = sum_imag_b
            theta_k = _fit_phase_offset(other_r, other_i, real_b, imag_b, v_k_valid)
            rot_r, rot_i = _rotate_complex(real_b, imag_b, theta_k)

        if len(active_ids) == 1 and rid in active_set:
            mag_corr = 1.0
            phase_rmse_rad = 0.0
        else:
            eval_mask = v_k_valid & (other_v > 0.5)
            if int(eval_mask.sum()) < 2:
                mag_corr = 0.0
            else:
                mean_other_mag1 = other_mag1[eval_mask] / other_v[eval_mask]
                mag_corr = _pearson_corr(mag1_b[eval_mask], mean_other_mag1)

            if not eval_mask.any() or float(np.sum(mag1_b[eval_mask])) <= 0.0:
                phase_rmse_rad = float(np.pi)
            else:
                phi_other = np.arctan2(other_i[eval_mask], other_r[eval_mask])
                phi_k = np.arctan2(rot_i[eval_mask], rot_r[eval_mask])
                dphi = np.angle(np.exp(1j * (phi_k - phi_other)))
                weights = mag1_b[eval_mask]
                phase_rmse_rad = float(np.sqrt(np.sum(weights * (dphi ** 2)) / np.sum(weights)))

        raw_records.append((rid, mag_corr, phase_rmse_rad, theta_k, fov_overlap))

    active_mask = np.array([rec[0] in active_set for rec in raw_records], dtype=bool)
    mag_z_scores = _modified_z_scores(
        np.array([rec[1] for rec in raw_records], dtype=np.float64),
        floor=1e-3,
        ref_mask=active_mask,
    )
    phase_z_scores = _modified_z_scores(
        np.array([rec[2] for rec in raw_records], dtype=np.float64),
        floor=1e-3,
        ref_mask=active_mask,
    )

    evals: list[_PassEval] = []
    for (rid, mag_corr, phase_rmse_rad, theta_k, fov_overlap), mag_z, phase_z in zip(
        raw_records, mag_z_scores, phase_z_scores
    ):
        evals.append(
            _PassEval(
                run_id=rid,
                mag_corr=mag_corr,
                mag_z=float(mag_z),
                phase_rmse_rad=phase_rmse_rad,
                phase_z=float(phase_z),
                global_phase_offset_rad=theta_k,
                fov_overlap=fov_overlap,
            )
        )
    return evals, active_offsets


def _flag_reasons(
    ev: _PassEval,
    phase_z_thresh: float,
    mag_z_thresh: float,
    min_mag_corr: float,
    min_fov_overlap: float,
    *,
    include_abs_mag_corr: bool = True,
) -> str:
    """Return semicolon-delimited failure reasons, or empty string if run passes all criteria."""
    reasons: list[str] = []
    if ev.phase_z > phase_z_thresh:
        reasons.append(f"phase_z={ev.phase_z:.2f}>{phase_z_thresh:.2f}")
    if ev.mag_z < -mag_z_thresh:
        reasons.append(f"mag_z={ev.mag_z:.2f}<-{mag_z_thresh:.2f}")
    if include_abs_mag_corr and ev.mag_corr < min_mag_corr:
        reasons.append(f"mag_corr={ev.mag_corr:.3f}<{min_mag_corr:.2f}")
    if ev.fov_overlap < min_fov_overlap:
        reasons.append(f"fov_overlap={ev.fov_overlap:.3f}<{min_fov_overlap:.2f}")
    return "; ".join(reasons)


def _format_qc_failure_error(
    evals: list[_PassEval],
    reasons_by_id: dict[str, str],
    min_inliers: int,
) -> str:
    n_inliers = sum(1 for r in reasons_by_id.values() if not r)
    summary = "; ".join(
        f"{ev.run_id}(mag_corr={ev.mag_corr:.3f}, mag_z={ev.mag_z:.2f}, "
        f"phase_rmse_rad={ev.phase_rmse_rad:.3f}, phase_z={ev.phase_z:.2f}, "
        f"fov_overlap={ev.fov_overlap:.3f}, reason={reasons_by_id[ev.run_id] or 'ok'})"
        for ev in evals
    )
    return (
        f"Only {n_inliers} inlier run(s) survived QC filtering, below min_inliers={min_inliers}. "
        f"Inspect QC metrics: {summary}"
    )


def detect_outliers(
    runs: list[FieldmapRun],
    cache: ResampledRunCache,
    brain_mask: np.ndarray,
    phase_z_thresh: float = 3.5,
    mag_z_thresh: float = 3.5,
    min_mag_corr: float = 0.70,
    min_fov_overlap: float = 0.80,
    disable_filter: bool = False,
    min_inliers: int = 2,
) -> tuple[list[RunMetrics], dict[str, float]]:
    """Run 2-pass robust outlier detection across aligned runs and return metrics + inlier offsets."""
    if not runs:
        raise ValueError("runs must not be empty")
    if min_inliers < 1:
        raise ValueError(f"min_inliers must be >= 1, got {min_inliers}")
    if phase_z_thresh <= 0.0 or mag_z_thresh <= 0.0:
        raise ValueError("phase_z_thresh and mag_z_thresh must be positive")
    if not -1.0 <= min_mag_corr <= 1.0:
        raise ValueError(f"min_mag_corr must be in [-1.0, 1.0], got {min_mag_corr}")
    if not 0.0 <= min_fov_overlap <= 1.0:
        raise ValueError(f"min_fov_overlap must be in [0.0, 1.0], got {min_fov_overlap}")

    run_ids = [r.run_id for r in runs]
    if len(set(run_ids)) != len(run_ids):
        raise ValueError("runs must not contain duplicate run_id values")
    for rid in run_ids:
        cache.path_for(rid)

    mask = np.asarray(brain_mask, dtype=bool)
    if mask.shape != cache.target_shape:
        raise ValueError(
            f"brain_mask shape {mask.shape} does not match cache target_shape {cache.target_shape}"
        )
    if not mask.any():
        raise ValueError("brain_mask must contain at least one True voxel")

    pass1_evals, pass1_offsets = _evaluate_pass(runs, cache, mask, active_ids=run_ids)

    if disable_filter:
        if len(runs) < min_inliers:
            raise RuntimeError(
                _format_qc_failure_error(
                    pass1_evals, {rid: "" for rid in run_ids}, min_inliers=min_inliers
                )
            )
        metrics = [
            RunMetrics(
                run_id=run.run_id,
                session=run.session,
                run=run.run,
                filename=run.phasediff_path.name,
                delta_te_s=run.delta_te,
                mag_corr=ev.mag_corr,
                mag_z=ev.mag_z,
                phase_rmse_rad=ev.phase_rmse_rad,
                phase_z=ev.phase_z,
                global_phase_offset_rad=ev.global_phase_offset_rad,
                fov_overlap=ev.fov_overlap,
                status="included",
                reason="",
            )
            for run, ev in zip(runs, pass1_evals)
        ]
        return metrics, pass1_offsets

    pass1_reasons = {
        ev.run_id: _flag_reasons(
            ev, phase_z_thresh, mag_z_thresh, min_mag_corr, min_fov_overlap
        )
        for ev in pass1_evals
    }
    pass1_survivors = [rid for rid in run_ids if not pass1_reasons[rid]]

    if len(pass1_survivors) == len(run_ids):
        if len(pass1_survivors) < min_inliers:
            raise RuntimeError(
                _format_qc_failure_error(pass1_evals, pass1_reasons, min_inliers=min_inliers)
            )
        final_evals = pass1_evals
        final_reasons = pass1_reasons
        final_offsets = pass1_offsets
    else:
        if len(pass1_survivors) >= min_inliers:
            pass2_active_ids = pass1_survivors
        else:
            # In small cohorts (N=3..4), a severe magnitude outlier can pull clean runs' arithmetic
            # leave-one-out mag_corr below min_mag_corr in Pass 1; peel off z-score/FOV outliers first.
            pass1_core_survivors = [
                ev.run_id
                for ev in pass1_evals
                if not _flag_reasons(
                    ev,
                    phase_z_thresh,
                    mag_z_thresh,
                    min_mag_corr,
                    min_fov_overlap,
                    include_abs_mag_corr=False,
                )
            ]
            if len(pass1_core_survivors) < len(run_ids) and len(pass1_core_survivors) >= min_inliers:
                pass2_active_ids = pass1_core_survivors
            else:
                raise RuntimeError(
                    _format_qc_failure_error(pass1_evals, pass1_reasons, min_inliers=min_inliers)
                )

        pass2_evals, pass2_offsets = _evaluate_pass(runs, cache, mask, active_ids=pass2_active_ids)
        pass2_reasons = {
            ev.run_id: _flag_reasons(
                ev, phase_z_thresh, mag_z_thresh, min_mag_corr, min_fov_overlap
            )
            for ev in pass2_evals
        }
        pass2_survivors = [rid for rid in run_ids if not pass2_reasons[rid]]
        if len(pass2_survivors) < min_inliers:
            raise RuntimeError(
                _format_qc_failure_error(pass2_evals, pass2_reasons, min_inliers=min_inliers)
            )

        final_evals = pass2_evals
        final_reasons = pass2_reasons
        if set(pass2_survivors) != set(pass2_active_ids):
            final_offsets = align_global_phase_offsets(cache, mask, active_ids=pass2_survivors)
        else:
            final_offsets = pass2_offsets

    metrics = []
    for run, ev in zip(runs, final_evals):
        reason = final_reasons[run.run_id]
        status = "outlier" if reason else "included"
        offset = final_offsets.get(run.run_id, ev.global_phase_offset_rad)
        metrics.append(
            RunMetrics(
                run_id=run.run_id,
                session=run.session,
                run=run.run,
                filename=run.phasediff_path.name,
                delta_te_s=run.delta_te,
                mag_corr=ev.mag_corr,
                mag_z=ev.mag_z,
                phase_rmse_rad=ev.phase_rmse_rad,
                phase_z=ev.phase_z,
                global_phase_offset_rad=offset,
                fov_overlap=ev.fov_overlap,
                status=status,
                reason=reason,
            )
        )

    return metrics, final_offsets

"""Disk-backed complex resampling, global phase-offset alignment, and wrap-free averaging."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import re

import nibabel as nib
import numpy as np

from meanfieldmap.models import FieldmapRun
from meanfieldmap.registration import resample_nifti_to_grid

logger = logging.getLogger(__name__)


def _safe_run_stem(idx: int, run_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_id).strip("_") or "run"
    return f"r{idx:04d}_{cleaned}"


def _build_native_nifti(data: np.ndarray, affine: np.ndarray) -> nib.Nifti1Image:
    """Construct a 3D float32 NIfTI image with explicit qform/sform code=1."""
    aff = np.asarray(affine, dtype=np.float64)
    img = nib.Nifti1Image(np.asarray(data, dtype=np.float32), aff)
    img.set_data_dtype(np.float32)
    img.header.set_slope_inter(1.0, 0.0)
    img.header.set_xyzt_units("mm")
    img.set_qform(aff, code=1)
    img.set_sform(aff, code=1)
    return img


def _rotate_complex(
    real: np.ndarray,
    imag: np.ndarray,
    theta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate complex array ``real + 1j * imag`` by ``exp(-1j * theta)`` in float64."""
    cos_t = float(np.cos(theta))
    sin_t = float(np.sin(theta))
    re64 = np.asarray(real, dtype=np.float64)
    im64 = np.asarray(imag, dtype=np.float64)
    return re64 * cos_t + im64 * sin_t, im64 * cos_t - re64 * sin_t


def _fit_phase_offset(
    ref_real: np.ndarray,
    ref_imag: np.ndarray,
    mov_real: np.ndarray,
    mov_imag: np.ndarray,
    mask: np.ndarray,
) -> float:
    """Compute circular phase offset theta = atan2(Im(sum ref* mov), Re(sum ref* mov))."""
    if not mask.any():
        return 0.0
    rr = np.asarray(ref_real[mask], dtype=np.float64)
    ri = np.asarray(ref_imag[mask], dtype=np.float64)
    mr = np.asarray(mov_real[mask], dtype=np.float64)
    mi = np.asarray(mov_imag[mask], dtype=np.float64)
    re_dot = float(np.sum(rr * mr + ri * mi))
    im_dot = float(np.sum(rr * mi - ri * mr))
    if re_dot == 0.0 and im_dot == 0.0:
        return 0.0
    return float(np.arctan2(im_dot, re_dot))


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Pearson correlation between two 1D arrays, returning 0.0 if degenerate."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.size < 2 or y.size < 2:
        return 0.0
    dx = x - np.mean(x)
    dy = y - np.mean(y)
    denom = float(np.sqrt(np.sum(dx * dx) * np.sum(dy * dy)))
    if denom <= 0.0 or not np.isfinite(denom):
        return 0.0
    return float(np.clip(np.sum(dx * dy) / denom, -1.0, 1.0))


@dataclass(frozen=True)
class ResampledRunData:
    """Single run's resampled target-grid arrays loaded on demand from disk."""

    run_id: str
    mag1: np.ndarray
    mag2: np.ndarray | None
    real: np.ndarray
    imag: np.ndarray
    valid_fov: np.ndarray


class ResampledRunCache:
    """Disk-backed handle streaming resampled per-run volumes from ``work_dir / 'resampled'``."""

    def __init__(
        self,
        cache_dir: Path,
        run_ids: list[str],
        run_files: dict[str, Path],
        has_mag2_map: dict[str, bool],
        target_shape: tuple[int, int, int],
        target_affine: np.ndarray,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self._run_ids = tuple(run_ids)
        self._run_files = dict(run_files)
        self._has_mag2 = dict(has_mag2_map)
        self.target_shape = tuple(int(d) for d in target_shape)
        self.target_affine = np.asarray(target_affine, dtype=np.float64).copy()

    @property
    def run_ids(self) -> list[str]:
        """Return ordered run identifiers stored in this cache."""
        return list(self._run_ids)

    def path_for(self, run_id: str) -> Path:
        """Return the ``.npz`` cache file path for ``run_id``."""
        if run_id not in self._run_files:
            raise KeyError(f"Unknown run_id in ResampledRunCache: {run_id!r}")
        return self._run_files[run_id]

    def has_mag2(self, run_id: str) -> bool:
        """Return whether ``run_id`` has a cached resampled ``magnitude2`` array."""
        if run_id not in self._has_mag2:
            raise KeyError(f"Unknown run_id in ResampledRunCache: {run_id!r}")
        return self._has_mag2[run_id]

    def _load_array(self, run_id: str, key: str) -> np.ndarray:
        with np.load(self.path_for(run_id)) as npz:
            return np.asarray(npz[key], dtype=np.float32)

    def load_mag1(self, run_id: str) -> np.ndarray:
        """Load resampled ``magnitude1`` (float32) for ``run_id``."""
        return self._load_array(run_id, "mag1")

    def load_mag2(self, run_id: str) -> np.ndarray | None:
        """Load resampled ``magnitude2`` (float32) for ``run_id``, or ``None`` if absent."""
        if not self.has_mag2(run_id):
            return None
        return self._load_array(run_id, "mag2")

    def load_complex(self, run_id: str) -> tuple[np.ndarray, np.ndarray]:
        """Load resampled complex components ``(real, imag)`` (float32) for ``run_id``."""
        with np.load(self.path_for(run_id)) as npz:
            return (
                np.asarray(npz["real"], dtype=np.float32),
                np.asarray(npz["imag"], dtype=np.float32),
            )

    def load_valid_fov(self, run_id: str) -> np.ndarray:
        """Load resampled valid-FOV coverage weights in ``[0, 1]`` (float32) for ``run_id``."""
        return self._load_array(run_id, "valid_fov")

    def load_phase(self, run_id: str) -> np.ndarray:
        """Compute wrapped resampled phase ``atan2(imag, real)`` in ``[-pi, pi)`` for ``run_id``."""
        real, imag = self.load_complex(run_id)
        phase = np.arctan2(imag.astype(np.float64), real.astype(np.float64)).astype(np.float32)
        return np.where(phase >= np.float32(np.pi), np.float32(-np.pi), phase)

    def load_run(self, run_id: str) -> ResampledRunData:
        """Load all resampled arrays for ``run_id`` in one archive open."""
        with np.load(self.path_for(run_id)) as npz:
            mag2 = np.asarray(npz["mag2"], dtype=np.float32) if self.has_mag2(run_id) else None
            return ResampledRunData(
                run_id=run_id,
                mag1=np.asarray(npz["mag1"], dtype=np.float32),
                mag2=mag2,
                real=np.asarray(npz["real"], dtype=np.float32),
                imag=np.asarray(npz["imag"], dtype=np.float32),
                valid_fov=np.asarray(npz["valid_fov"], dtype=np.float32),
            )


@dataclass
class AveragingResult:
    """Final coverage-weighted complex and magnitude averages on the target grid."""

    mean_mag1: np.ndarray
    mean_mag2: np.ndarray | None
    mean_phase_rad: np.ndarray
    coverage_weight: np.ndarray
    valid_mask: np.ndarray
    mag2_omitted_reason: str | None = None


def _resample_array(
    data: np.ndarray,
    native_affine: np.ndarray,
    grid_path: Path,
    tx_list: list[str],
    *,
    clamp_nonnegative: bool = False,
    clamp_unit_interval: bool = False,
) -> np.ndarray:
    """Resample one 3D float32 array onto ``grid_path`` and sanitize non-finite/boundary values."""
    warped = resample_nifti_to_grid(
        _build_native_nifti(data, native_affine),
        grid_path,
        tx_list,
        interpolator="linear",
    )
    clean = np.where(np.isfinite(warped), warped, np.float32(0.0)).astype(np.float32)
    if clamp_unit_interval:
        return np.clip(clean, np.float32(0.0), np.float32(1.0)).astype(np.float32)
    if clamp_nonnegative:
        return np.clip(clean, np.float32(0.0), None).astype(np.float32)
    return clean


def resample_runs_complex(
    runs: list[FieldmapRun],
    norm_mag1: list[np.ndarray],
    norm_mag2: list[np.ndarray | None],
    phase_rad: list[np.ndarray],
    target_grid_path: Path,
    transforms: dict[str, list[str]],
    work_dir: Path,
) -> ResampledRunCache:
    """Resample normalized magnitudes, complex phasors, and FOV masks to the target grid."""
    if not runs:
        raise ValueError("runs must not be empty")
    n_runs = len(runs)
    if len(norm_mag1) != n_runs or len(norm_mag2) != n_runs or len(phase_rad) != n_runs:
        raise ValueError(
            "runs, norm_mag1, norm_mag2, and phase_rad must all have the same length"
        )

    run_ids = [r.run_id for r in runs]
    if len(set(run_ids)) != len(run_ids):
        raise ValueError("runs must not contain duplicate run_id values")

    grid_path = Path(target_grid_path)
    if not grid_path.is_file():
        raise FileNotFoundError(f"Target grid NIfTI does not exist: {grid_path}")
    grid_img = nib.load(grid_path)
    target_shape = tuple(int(dim) for dim in grid_img.shape[:3])
    target_affine = np.asarray(grid_img.affine, dtype=np.float64).copy()

    cache_dir = Path(work_dir) / "resampled"
    cache_dir.mkdir(parents=True, exist_ok=True)

    run_files: dict[str, Path] = {}
    has_mag2_map: dict[str, bool] = {}

    for idx, (run, m1_arr, m2_arr, ph_arr) in enumerate(
        zip(runs, norm_mag1, norm_mag2, phase_rad)
    ):
        if run.run_id not in transforms:
            raise ValueError(f"Missing transform list for run_id {run.run_id!r}")
        tx_list = transforms[run.run_id]

        m1_raw = np.asarray(m1_arr, dtype=np.float32)
        ph_raw = np.asarray(ph_arr, dtype=np.float64)
        if m1_raw.ndim != 3 or ph_raw.shape != m1_raw.shape:
            raise ValueError(
                f"Run {run.run_id!r} mag1 shape {m1_raw.shape} and phase shape {ph_raw.shape} "
                "must be matching 3D arrays"
            )
        if m2_arr is not None:
            m2_raw = np.asarray(m2_arr, dtype=np.float32)
            if m2_raw.shape != m1_raw.shape:
                raise ValueError(
                    f"Run {run.run_id!r} mag2 shape {m2_raw.shape} does not match mag1 shape {m1_raw.shape}"
                )
        else:
            m2_raw = None

        native_mag1_img = nib.load(run.magnitude1_path)
        native_affine = np.asarray(native_mag1_img.affine, dtype=np.float64)
        is_valid_ndim = native_mag1_img.ndim == 3 or (
            native_mag1_img.ndim == 4 and native_mag1_img.shape[3] == 1
        )
        if not is_valid_ndim or native_mag1_img.shape[:3] != m1_raw.shape:
            raise ValueError(
                f"Run {run.run_id!r} native NIfTI shape {native_mag1_img.shape} "
                f"does not match array shape {m1_raw.shape}"
            )

        m1_native = np.where(np.isfinite(m1_raw) & (m1_raw > 0.0), m1_raw, np.float32(0.0)).astype(
            np.float32
        )
        finite_phi = np.isfinite(ph_raw)
        safe_phi = np.where(finite_phi, ph_raw, 0.0)
        # Weight complex phasors by normalized magnitude before resampling so air phase does not bleed into cortex.
        r_native = np.where(finite_phi, m1_native * np.cos(safe_phi), 0.0).astype(np.float32)
        i_native = np.where(finite_phi, m1_native * np.sin(safe_phi), 0.0).astype(np.float32)
        v_native = np.ones(m1_native.shape, dtype=np.float32)

        arrays_to_save: dict[str, np.ndarray] = {
            "mag1": _resample_array(
                m1_native, native_affine, grid_path, tx_list, clamp_nonnegative=True
            ),
            "real": _resample_array(r_native, native_affine, grid_path, tx_list),
            "imag": _resample_array(i_native, native_affine, grid_path, tx_list),
            "valid_fov": _resample_array(
                v_native, native_affine, grid_path, tx_list, clamp_unit_interval=True
            ),
        }
        if m2_raw is not None:
            m2_native = np.where(
                np.isfinite(m2_raw) & (m2_raw > 0.0), m2_raw, np.float32(0.0)
            ).astype(np.float32)
            arrays_to_save["mag2"] = _resample_array(
                m2_native, native_affine, grid_path, tx_list, clamp_nonnegative=True
            )
            has_mag2_map[run.run_id] = True
        else:
            has_mag2_map[run.run_id] = False

        out_path = cache_dir / f"{_safe_run_stem(idx, run.run_id)}.npz"
        np.savez(out_path, **arrays_to_save)
        run_files[run.run_id] = out_path

    return ResampledRunCache(
        cache_dir=cache_dir,
        run_ids=run_ids,
        run_files=run_files,
        has_mag2_map=has_mag2_map,
        target_shape=target_shape,
        target_affine=target_affine,
    )


def align_global_phase_offsets(
    cache: ResampledRunCache,
    brain_mask: np.ndarray,
    active_ids: list[str] | None = None,
) -> dict[str, float]:
    """Estimate per-run global phase offsets (rad) via 2-pass leave-one-out complex alignment."""
    ids = cache.run_ids if active_ids is None else list(active_ids)
    if not ids:
        raise ValueError("active_ids must not be empty")
    if len(set(ids)) != len(ids):
        raise ValueError("active_ids must not contain duplicate identifiers")
    for rid in ids:
        cache.path_for(rid)

    mask = np.asarray(brain_mask, dtype=bool)
    if mask.shape != cache.target_shape:
        raise ValueError(
            f"brain_mask shape {mask.shape} does not match cache target_shape {cache.target_shape}"
        )
    if not mask.any():
        raise ValueError("brain_mask must contain at least one True voxel")

    if len(ids) == 1:
        return {ids[0]: 0.0}

    n_brain = int(mask.sum())
    sum_mag1_b = np.zeros(n_brain, dtype=np.float64)
    sum_v_b = np.zeros(n_brain, dtype=np.float64)
    for rid in ids:
        sum_mag1_b += cache.load_mag1(rid)[mask]
        sum_v_b += cache.load_valid_fov(rid)[mask]

    mean_mag1_b = np.where(sum_v_b > 0.0, sum_mag1_b / np.maximum(sum_v_b, 1e-6), 0.0)
    corr_scores = [(_pearson_corr(cache.load_mag1(rid)[mask], mean_mag1_b), rid) for rid in ids]
    corr_scores.sort(key=lambda item: item[0], reverse=True)
    ranked_ids = [rid for _, rid in corr_scores]

    def _run_pass1(ref_id: str) -> tuple[dict[str, float], np.ndarray, np.ndarray, float]:
        ref_r_full, ref_i_full = cache.load_complex(ref_id)
        ref_r_b = ref_r_full[mask].astype(np.float64, copy=False)
        ref_i_b = ref_i_full[mask].astype(np.float64, copy=False)

        pass1_offsets: dict[str, float] = {}
        sum_real_b = np.zeros(n_brain, dtype=np.float64)
        sum_imag_b = np.zeros(n_brain, dtype=np.float64)
        total_abs = 0.0

        for rid in ids:
            real_full, imag_full = cache.load_complex(rid)
            v_b = cache.load_valid_fov(rid)[mask]
            bk = v_b > 0.99
            real_b = real_full[mask].astype(np.float64, copy=False)
            imag_b = imag_full[mask].astype(np.float64, copy=False)

            theta = 0.0 if rid == ref_id else _fit_phase_offset(ref_r_b, ref_i_b, real_b, imag_b, bk)
            pass1_offsets[rid] = theta
            rot_r, rot_i = _rotate_complex(real_b, imag_b, theta)
            sum_real_b += rot_r
            sum_imag_b += rot_i
            if bk.any():
                total_abs += float(np.sum(np.hypot(real_b[bk], imag_b[bk])))

        coherence = float(np.sum(np.hypot(sum_real_b, sum_imag_b))) / max(total_abs, 1e-12)
        return pass1_offsets, sum_real_b, sum_imag_b, coherence

    pass1_offsets, sum_real_b, sum_imag_b, coherence = _run_pass1(ranked_ids[0])
    # Guard against a phase-corrupted run winning mag1 correlation and collapsing Pass 1 coherence.
    if len(ids) >= 3 and coherence < 0.5:
        for alt_id in ranked_ids[1:5]:
            alt_offsets, alt_r, alt_i, alt_coh = _run_pass1(alt_id)
            if alt_coh > coherence:
                pass1_offsets, sum_real_b, sum_imag_b, coherence = alt_offsets, alt_r, alt_i, alt_coh
            if coherence >= 0.5:
                break

    refined_offsets: dict[str, float] = {}
    for rid in ids:
        real_full, imag_full = cache.load_complex(rid)
        v_b = cache.load_valid_fov(rid)[mask]
        bk = v_b > 0.99
        if not bk.any():
            refined_offsets[rid] = pass1_offsets[rid]
            continue

        real_b = real_full[mask].astype(np.float64, copy=False)
        imag_b = imag_full[mask].astype(np.float64, copy=False)
        rot_r, rot_i = _rotate_complex(real_b, imag_b, pass1_offsets[rid])
        s_minus_r = sum_real_b - rot_r
        s_minus_i = sum_imag_b - rot_i

        theta_2 = _fit_phase_offset(s_minus_r, s_minus_i, real_b, imag_b, bk)
        if theta_2 == 0.0 and float(np.sum(np.hypot(s_minus_r[bk], s_minus_i[bk]))) == 0.0:
            refined_offsets[rid] = pass1_offsets[rid]
        else:
            refined_offsets[rid] = theta_2

    return refined_offsets


def compute_final_averages(
    cache: ResampledRunCache,
    inlier_ids: list[str],
    phase_offsets: dict[str, float],
    min_coverage_fraction: float = 0.0,
    brain_mask: np.ndarray | None = None,
) -> AveragingResult:
    """Stream over inliers to compute coverage-weighted magnitude and zero-centered complex phase."""
    if not inlier_ids:
        raise ValueError("inlier_ids must not be empty")
    if len(set(inlier_ids)) != len(inlier_ids):
        raise ValueError("inlier_ids must not contain duplicate identifiers")
    if not 0.0 <= min_coverage_fraction <= 1.0:
        raise ValueError(
            f"min_coverage_fraction must be in [0.0, 1.0], got {min_coverage_fraction}"
        )
    for rid in inlier_ids:
        cache.path_for(rid)
        if rid not in phase_offsets:
            raise KeyError(f"Missing phase offset for inlier run_id {rid!r}")

    shape = cache.target_shape
    if brain_mask is not None:
        bmask = np.asarray(brain_mask, dtype=bool)
        if bmask.shape != shape:
            raise ValueError(
                f"brain_mask shape {bmask.shape} does not match cache target_shape {shape}"
            )
    else:
        bmask = None

    missing_mag2 = [rid for rid in inlier_ids if not cache.has_mag2(rid)]
    include_mag2 = len(missing_mag2) == 0
    mag2_omitted_reason: str | None = None
    if 0 < len(missing_mag2) < len(inlier_ids):
        mag2_omitted_reason = (
            f"magnitude2 missing in {len(missing_mag2)}/{len(inlier_ids)} inlier run(s): "
            f"{', '.join(missing_mag2)}"
        )
        logger.warning("Omitting magnitude2 from final average: %s", mag2_omitted_reason)

    sum_mag1 = np.zeros(shape, dtype=np.float64)
    sum_mag2 = np.zeros(shape, dtype=np.float64) if include_mag2 else None
    sum_real = np.zeros(shape, dtype=np.float64)
    sum_imag = np.zeros(shape, dtype=np.float64)
    coverage_weight = np.zeros(shape, dtype=np.float64)

    for rid in inlier_ids:
        mag1 = cache.load_mag1(rid)
        real, imag = cache.load_complex(rid)
        valid_fov = cache.load_valid_fov(rid)
        rot_r, rot_i = _rotate_complex(real, imag, float(phase_offsets[rid]))

        sum_mag1 += mag1
        sum_real += rot_r
        sum_imag += rot_i
        coverage_weight += valid_fov
        if sum_mag2 is not None:
            mag2 = cache.load_mag2(rid)
            if mag2 is None:  # pragma: no cover - guarded by include_mag2
                raise RuntimeError(f"Expected magnitude2 in cache for {rid!r}")
            sum_mag2 += mag2

    coverage_weight_f32 = coverage_weight.astype(np.float32)
    threshold = max(0.5, float(min_coverage_fraction) * float(len(inlier_ids)))
    valid_mask = coverage_weight_f32 >= threshold

    denom = np.maximum(coverage_weight, 1e-6)
    mean_mag1 = np.where(valid_mask, sum_mag1 / denom, 0.0).astype(np.float32)
    mean_mag2 = (
        np.where(valid_mask, sum_mag2 / denom, 0.0).astype(np.float32)
        if sum_mag2 is not None
        else None
    )

    # Center the global constant phase offset around 0 rad so [0, 2*pi) encoding always crosses 0
    # and preserves scale under sdcflows.utils.phasemanip.au2rads even for non-wrapping fields.
    if bmask is not None:
        candidate_ref = bmask & valid_mask
        ref_mask = candidate_ref if candidate_ref.any() else valid_mask
    else:
        ref_mask = valid_mask

    if ref_mask.any():
        s_ref_real = float(np.sum(sum_real[ref_mask]))
        s_ref_imag = float(np.sum(sum_imag[ref_mask]))
        if s_ref_real != 0.0 or s_ref_imag != 0.0:
            global_mean_phase = float(np.arctan2(s_ref_imag, s_ref_real))
            sum_real, sum_imag = _rotate_complex(sum_real, sum_imag, global_mean_phase)

    raw_phase = np.arctan2(sum_imag, sum_real).astype(np.float32)
    raw_phase = np.where(raw_phase >= np.float32(np.pi), np.float32(-np.pi), raw_phase)
    raw_phase = np.where(raw_phase == 0.0, np.float32(0.0), raw_phase)
    mean_phase_rad = np.where(valid_mask, raw_phase, np.float32(0.0)).astype(np.float32)

    return AveragingResult(
        mean_mag1=mean_mag1,
        mean_mag2=mean_mag2,
        mean_phase_rad=mean_phase_rad,
        coverage_weight=coverage_weight_f32,
        valid_mask=valid_mask,
        mag2_omitted_reason=mag2_omitted_reason,
    )

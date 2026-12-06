"""Unbiased rigid-body template registration, oversampled grid, and reference alignment."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import itertools
import logging
from pathlib import Path
import re
import tempfile
from typing import Iterator

import ants
import nibabel as nib
import numpy as np

from meanfieldmap.phase import compute_foreground_mask, normalize_magnitudes

logger = logging.getLogger(__name__)

_RAS_TO_LPS_3X3 = np.diag([-1.0, -1.0, 1.0])
_RAS_TO_LPS_4X4 = np.diag([-1.0, -1.0, 1.0, 1.0])


@dataclass
class TemplateRegistrationResult:
    """Outputs of unbiased multi-run rigid-body template construction and registration."""

    target_grid_path: Path
    target_affine: np.ndarray
    target_shape: tuple[int, int, int]
    transforms: dict[str, list[str]]
    mean_mag1_template: np.ndarray
    brain_mask: np.ndarray


@contextmanager
def _ants_random_seed(random_seed: int | None) -> Iterator[None]:
    """Temporarily set ANTsPy's global random seed without toggling strict Repro mode."""
    prev_seed = ants.config._random_seed
    ants.config._random_seed = random_seed
    try:
        yield
    finally:
        ants.config._random_seed = prev_seed


def _build_nifti_3d(
    data: np.ndarray,
    affine: np.ndarray,
    *,
    dtype: type[np.floating] | type[np.integer] = np.float32,
) -> nib.Nifti1Image:
    """Create a 3D nibabel NIfTI image with explicit qform/sform code=1 and unit scaling."""
    aff = np.asarray(affine, dtype=np.float64).copy()
    arr = np.asarray(data, dtype=dtype)
    img = nib.Nifti1Image(arr, aff)
    img.set_data_dtype(dtype)
    img.header.set_slope_inter(1.0, 0.0)
    img.header.set_xyzt_units("mm")
    img.set_qform(aff, code=1)
    img.set_sform(aff, code=1)
    return img


def _sanitize_nifti_3d(
    img: nib.Nifti1Image,
    *,
    clamp_nonnegative: bool = False,
) -> nib.Nifti1Image:
    """Return a clean float32 3D NIfTI image with explicit qform and sform code=1."""
    data = np.asarray(img.get_fdata(dtype=np.float32))
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"Expected a 3D NIfTI image, got shape {data.shape}")

    finite = np.isfinite(data)
    if clamp_nonnegative:
        clean = np.where(finite & (data > 0.0), data, np.float32(0.0)).astype(np.float32)
    else:
        clean = np.where(finite, data, np.float32(0.0)).astype(np.float32)

    return _build_nifti_3d(clean, np.asarray(img.affine, dtype=np.float64), dtype=np.float32)


def _save_nifti_3d(
    data: np.ndarray,
    affine: np.ndarray,
    out_path: Path,
    *,
    dtype: type[np.floating] | type[np.integer] = np.float32,
) -> Path:
    """Save a 3D array and affine to disk with consistent qform/sform headers."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(_build_nifti_3d(data, affine, dtype=dtype), out_path)
    return out_path


def _nifti_to_ants(
    img: nib.Nifti1Image,
    work_dir: Path | None = None,
    *,
    clamp_nonnegative: bool = False,
) -> ants.ANTsImage:
    """Convert a 3D nibabel NIfTI image to ANTsImage via a temp file for exact header parity."""
    clean = _sanitize_nifti_3d(img, clamp_nonnegative=clamp_nonnegative)
    parent = Path(work_dir) if work_dir is not None else None
    if parent is not None:
        parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as tmp_dir:
        tmp_path = Path(tmp_dir) / "img.nii.gz"
        nib.save(clean, tmp_path)
        return ants.image_read(str(tmp_path))


def _project_to_so3(mat: np.ndarray) -> np.ndarray:
    """Project a 3x3 matrix onto the nearest proper rotation in SO(3)."""
    u, _, vt = np.linalg.svd(np.asarray(mat, dtype=np.float64))
    rot = u @ vt
    if np.linalg.det(rot) < 0.0:
        u[:, -1] *= -1.0
        rot = u @ vt
    return rot


def _extract_orthonormal_directions(affine: np.ndarray) -> np.ndarray:
    """Extract the 3x3 orthonormal column direction matrix from an affine (preserving handedness)."""
    linear = np.asarray(affine[:3, :3], dtype=np.float64)
    norms = np.linalg.norm(linear, axis=0)
    if np.any(norms <= 0.0):
        raise ValueError("Reference affine has degenerate zero-length axis column.")
    unit_cols = linear / norms
    u, _, vt = np.linalg.svd(unit_cols)
    return u @ vt


def _read_rigid_lps_matrix(transform_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read an ITK affine/rigid transform file into a 4x4 LPS matrix and center point."""
    tx = ants.read_transform(str(transform_path))
    params = np.asarray(tx.parameters, dtype=np.float64)
    center = np.asarray(tx.fixed_parameters, dtype=np.float64)
    if params.size < 12 or center.size < 3:
        raise ValueError(
            f"Expected 3D affine/rigid transform parameters in {transform_path}, "
            f"got {params.size} params and {center.size} fixed_parameters."
        )
    rot = _project_to_so3(params[:9].reshape(3, 3))
    offset = params[9:12]
    translation = offset + center - rot @ center

    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = translation
    return mat, center


def _write_rigid_lps_matrix(mat_lps: np.ndarray, out_path: Path) -> Path:
    """Write a 4x4 rigid LPS matrix to an ITK .mat transform file."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rot = _project_to_so3(mat_lps[:3, :3])
    translation = np.asarray(mat_lps[:3, 3], dtype=np.float64)
    tx = ants.create_ants_transform(
        transform_type="AffineTransform",
        precision="float",
        dimension=3,
        matrix=rot,
        translation=translation,
        center=np.zeros(3, dtype=np.float64),
    )
    ants.write_transform(tx, str(out_path))
    return out_path


def _compute_mean_rigid_lps(
    pull_matrices: list[np.ndarray],
    pivot_lps: np.ndarray,
) -> np.ndarray:
    """Compute the SE(3) mean of rigid LPS transforms around a physical pivot point."""
    r_sum = np.sum([mat[:3, :3] for mat in pull_matrices], axis=0)
    r_mean = _project_to_so3(r_sum)
    transformed_pivots = np.array(
        [mat[:3, :3] @ pivot_lps + mat[:3, 3] for mat in pull_matrices],
        dtype=np.float64,
    )
    pivot_mean = np.mean(transformed_pivots, axis=0)
    b_mean = pivot_mean - r_mean @ pivot_lps

    mean_mat = np.eye(4, dtype=np.float64)
    mean_mat[:3, :3] = r_mean
    mean_mat[:3, 3] = b_mean
    return mean_mat


def _rigid_schedule(fixed: ants.ANTsImage, moving: ants.ANTsImage) -> dict[str, object]:
    """Choose multi-resolution shrink/smoothing parameters suited to volume dimensions."""
    min_dim = min(min(fixed.shape), min(moving.shape))
    if min_dim >= 40:
        return {
            "aff_shrink_factors": (4, 2, 1),
            "aff_smoothing_sigmas": (2, 1, 0),
            "aff_iterations": (1500, 1000, 500),
            "aff_random_sampling_rate": 0.25,
        }
    if min_dim >= 24:
        return {
            "aff_shrink_factors": (3, 2, 1),
            "aff_smoothing_sigmas": (1, 1, 0),
            "aff_iterations": (1200, 800, 400),
            "aff_random_sampling_rate": 0.5,
        }
    return {
        "aff_shrink_factors": (2, 1),
        "aff_smoothing_sigmas": (1, 0),
        "aff_iterations": (800, 400),
        "aff_random_sampling_rate": 1.0,
    }


def _register_rigid(
    fixed: ants.ANTsImage,
    moving: ants.ANTsImage,
    outprefix: Path,
    random_seed: int,
) -> list[str]:
    """Run deterministic 6-DOF Mattes MI rigid registration and return forward transform paths."""
    outprefix.parent.mkdir(parents=True, exist_ok=True)
    for stale in outprefix.parent.glob(f"{outprefix.name}*"):
        stale.unlink()
    with _ants_random_seed(random_seed):
        reg = ants.registration(
            fixed=fixed,
            moving=moving,
            type_of_transform="Rigid",
            aff_metric="mattes",
            aff_sampling=32,
            outprefix=str(outprefix),
            **_rigid_schedule(fixed, moving),
        )
    return [str(p) for p in reg["fwdtransforms"]]


def _n4_correct_magnitude_internal(
    mag_nii: nib.Nifti1Image,
    work_dir: Path | None = None,
) -> ants.ANTsImage:
    """Run N4 bias-field correction on a magnitude NIfTI within its Otsu foreground mask."""
    clean_nii = _sanitize_nifti_3d(mag_nii, clamp_nonnegative=True)
    data = np.asarray(clean_nii.dataobj, dtype=np.float32)
    mask = compute_foreground_mask(data)

    ants_img = _nifti_to_ants(clean_nii, work_dir=work_dir)
    if not mask.any():
        return ants_img

    ants_mask = _nifti_to_ants(_build_nifti_3d(mask.astype(np.float32), clean_nii.affine), work_dir=work_dir)
    shrink_factor = 4 if min(data.shape) >= 48 else 2
    return ants.n4_bias_field_correction(ants_img, mask=ants_mask, shrink_factor=shrink_factor)


def n4_correct_magnitude(mag_nii: nib.Nifti1Image) -> ants.ANTsImage:
    """Compute foreground mask and run N4 bias-field correction on a 3D magnitude NIfTI."""
    return _n4_correct_magnitude_internal(mag_nii, work_dir=None)


def select_medoid_index(mag_images: list[nib.Nifti1Image]) -> int:
    """Pick the run index whose foreground mask RAS center-of-mass is closest to the group median."""
    if not mag_images:
        raise ValueError("mag_images must not be empty")

    centers_ras: list[np.ndarray] = []
    for mag_nii in mag_images:
        data = np.asarray(mag_nii.get_fdata(dtype=np.float32))
        if data.ndim != 3:
            raise ValueError(f"Expected 3D magnitude image, got shape {data.shape}")
        mask = compute_foreground_mask(data)
        if mask.any():
            mean_ijk = np.argwhere(mask).mean(axis=0)
        else:
            mean_ijk = (np.asarray(data.shape[:3], dtype=np.float64) - 1.0) / 2.0
        ras = (np.asarray(mag_nii.affine, dtype=np.float64) @ np.append(mean_ijk, 1.0))[:3]
        centers_ras.append(ras)

    stacked = np.vstack(centers_ras)
    median_center = np.median(stacked, axis=0)
    dists = np.linalg.norm(stacked - median_center, axis=1)
    return int(np.argmin(dists))


def build_oversampled_grid(
    ref_affine: np.ndarray,
    aligned_bounds_mm: tuple[np.ndarray, np.ndarray],
    voxel_size: float,
    pad_voxels: int = 2,
) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Construct an isotropic target grid affine and 3D shape covering aligned bounds plus padding.

    ``aligned_bounds_mm`` is ``(min_mm, max_mm)`` expressed in the orthonormal axis frame of
    ``ref_affine``'s columns (``R_ref.T @ p_ras``), which equals RAS coordinates when
    ``ref_affine[:3, :3]`` is positive diagonal.
    """
    if not np.isfinite(voxel_size) or voxel_size <= 0.0:
        raise ValueError(f"voxel_size must be finite and positive, got {voxel_size}")
    if pad_voxels < 0:
        raise ValueError(f"pad_voxels must be non-negative, got {pad_voxels}")

    min_mm = np.asarray(aligned_bounds_mm[0], dtype=np.float64)
    max_mm = np.asarray(aligned_bounds_mm[1], dtype=np.float64)
    if min_mm.shape != (3,) or max_mm.shape != (3,):
        raise ValueError("aligned_bounds_mm must contain two 3-element arrays (min_mm, max_mm).")
    if not (np.all(np.isfinite(min_mm)) and np.all(np.isfinite(max_mm))):
        raise ValueError(
            f"aligned_bounds_mm must contain finite coordinates, got min={min_mm}, max={max_mm}"
        )
    if np.any(max_mm < min_mm):
        raise ValueError(f"aligned_bounds_mm has max < min: min={min_mm}, max={max_mm}")

    rot_dir = _extract_orthonormal_directions(ref_affine)
    vox = float(voxel_size)
    origin_local = min_mm - float(pad_voxels) * vox
    end_local = max_mm + float(pad_voxels) * vox
    shape = tuple(
        int(np.ceil((end_local[axis] - origin_local[axis]) / vox)) + 1
        for axis in range(3)
    )

    target_affine = np.eye(4, dtype=np.float64)
    target_affine[:3, :3] = rot_dir * vox
    target_affine[:3, 3] = rot_dir @ origin_local
    return target_affine, shape


def resample_nifti_to_grid(
    img: nib.Nifti1Image,
    target_grid_path: Path,
    transformlist: list[str],
    interpolator: str = "linear",
) -> np.ndarray:
    """Resample a 3D nibabel NIfTI onto a target grid NIfTI using ANTs transforms."""
    grid_path = Path(target_grid_path)
    if not grid_path.is_file():
        raise FileNotFoundError(f"Target grid NIfTI does not exist: {grid_path}")

    fixed_ants = ants.image_read(str(grid_path))
    moving_ants = _nifti_to_ants(img, clamp_nonnegative=False)
    warped = ants.apply_transforms(
        fixed=fixed_ants,
        moving=moving_ants,
        transformlist=[str(t) for t in transformlist],
        interpolator=interpolator,
        defaultvalue=0.0,
    )
    return np.asarray(warped.numpy(), dtype=np.float32)


def _compute_aligned_union_bounds_local(
    mag_images: list[nib.Nifti1Image],
    pull_matrices_lps: list[np.ndarray],
    g_lps: np.ndarray,
    recentered_affine: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute min/max bounds of all runs' outer FOV corners in recentered local grid axes."""
    rot_dir = _extract_orthonormal_directions(recentered_affine)
    local_points: list[np.ndarray] = []

    for mag_nii, m_pull in zip(mag_images, pull_matrices_lps):
        nx, ny, nz = mag_nii.shape[:3]
        corners_ijk = np.array(
            list(itertools.product((-0.5, nx - 0.5), (-0.5, ny - 0.5), (-0.5, nz - 0.5))),
            dtype=np.float64,
        )
        aff = np.asarray(mag_nii.affine, dtype=np.float64)
        corners_ras = corners_ijk @ aff[:3, :3].T + aff[:3, 3]
        corners_lps = corners_ras @ _RAS_TO_LPS_3X3.T

        # Map native LPS -> recentered template LPS: p_tpl = G(M_pull^{-1}(p_native)).
        m_to_tpl_lps = g_lps @ np.linalg.inv(m_pull)
        tpl_lps = corners_lps @ m_to_tpl_lps[:3, :3].T + m_to_tpl_lps[:3, 3]
        tpl_ras = tpl_lps @ _RAS_TO_LPS_3X3.T
        local_coords = tpl_ras @ rot_dir
        local_points.append(local_coords)

    stacked = np.vstack(local_points)
    return np.min(stacked, axis=0), np.max(stacked, axis=0)


def _normalize_ants_by_foreground(ants_images: list[ants.ANTsImage]) -> list[ants.ANTsImage]:
    """Scale each ANTsImage to the group foreground median for balanced template averaging."""
    arrays = [np.clip(np.asarray(img.numpy(), dtype=np.float32), 0.0, None) for img in ants_images]
    norm_arrays, _, _, _ = normalize_magnitudes(arrays)
    return [
        ants.from_numpy(
            arr,
            origin=img.origin,
            spacing=img.spacing,
            direction=img.direction,
        )
        for arr, img in zip(norm_arrays, ants_images)
    ]


def _coverage_weighted_average_ants(
    fixed_ants: ants.ANTsImage,
    moving_ants_list: list[ants.ANTsImage],
    transform_lists: list[list[str]],
) -> np.ndarray:
    """Resample non-negative ANTsImages and average normalized by linear FOV coverage."""
    shape = fixed_ants.shape
    sum_val = np.zeros(shape, dtype=np.float64)
    sum_cov = np.zeros(shape, dtype=np.float64)

    for mov, tx_list in zip(moving_ants_list, transform_lists):
        warped = ants.apply_transforms(
            fixed=fixed_ants,
            moving=mov,
            transformlist=tx_list,
            interpolator="linear",
            defaultvalue=0.0,
        )
        ones = ants.from_numpy(
            np.ones(mov.shape, dtype=np.float32),
            origin=mov.origin,
            spacing=mov.spacing,
            direction=mov.direction,
        )
        cov = ants.apply_transforms(
            fixed=fixed_ants,
            moving=ones,
            transformlist=tx_list,
            interpolator="linear",
            defaultvalue=0.0,
        )
        sum_val += np.clip(np.asarray(warped.numpy(), dtype=np.float64), 0.0, None)
        sum_cov += np.clip(np.asarray(cov.numpy(), dtype=np.float64), 0.0, 1.0)

    return np.where(sum_cov >= 0.5, sum_val / np.maximum(sum_cov, 1e-6), 0.0).astype(np.float32)


def _prepare_reference_3d(reference_path: Path, work_dir: Path) -> tuple[Path, np.ndarray, tuple[int, int, int]]:
    """Load 3D or 4D reference NIfTI, collapse axis 3 if 4D, and save clean 3D grid in work_dir."""
    ref_path = Path(reference_path)
    if not ref_path.is_file():
        raise FileNotFoundError(f"Reference image does not exist: {ref_path}")

    ref_img = nib.load(ref_path)
    if ref_img.ndim == 4:
        if ref_img.shape[3] < 1:
            raise ValueError(f"4D reference image has empty time axis: {ref_path}")
        ref_data = np.asarray(ref_img.get_fdata(dtype=np.float32)).mean(axis=3)
    elif ref_img.ndim == 3:
        ref_data = np.asarray(ref_img.get_fdata(dtype=np.float32))
    else:
        raise ValueError(f"Reference image must be 3D or 4D, got {ref_img.ndim}D: {ref_path}")

    ref_data = np.where(np.isfinite(ref_data), ref_data, np.float32(0.0)).astype(np.float32)
    ref_affine = np.asarray(ref_img.affine, dtype=np.float64).copy()
    ref_shape = tuple(int(dim) for dim in ref_data.shape[:3])
    out_path = _save_nifti_3d(ref_data, ref_affine, work_dir / "reference_3d.nii.gz")
    return out_path, ref_affine, ref_shape


def _safe_run_stem(idx: int, run_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_id).strip("_") or "run"
    return f"r{idx:04d}_{cleaned}"


def build_unbiased_template_and_register(
    run_ids: list[str],
    mag1_images: list[nib.Nifti1Image],
    work_dir: Path,
    voxel_size: float | None = 1.0,
    reference_path: Path | None = None,
    random_seed: int = 42,
) -> TemplateRegistrationResult:
    """Build an unbiased 2-pass rigid-body template and return per-run transforms and brain mask."""
    if not run_ids:
        raise ValueError("run_ids must not be empty")
    if len(run_ids) != len(mag1_images):
        raise ValueError(
            f"run_ids length ({len(run_ids)}) does not match mag1_images length ({len(mag1_images)})"
        )
    if len(set(run_ids)) != len(run_ids):
        raise ValueError("run_ids must not contain duplicate identifiers")
    if voxel_size is None:
        if reference_path is None:
            raise ValueError("voxel_size must be provided when reference_path is None")
        effective_voxel_size = 1.0
    elif not np.isfinite(voxel_size) or voxel_size <= 0.0:
        raise ValueError(f"voxel_size must be finite and positive, got {voxel_size}")
    else:
        effective_voxel_size = float(voxel_size)

    work_dir = Path(work_dir)
    transforms_dir = work_dir / "transforms"
    transforms_dir.mkdir(parents=True, exist_ok=True)

    ref_3d_info = _prepare_reference_3d(reference_path, work_dir) if reference_path is not None else None

    # Normalize raw magnitude1 intensities for unbiased template intensity averaging.
    clean_mag1_niftis = [_sanitize_nifti_3d(img, clamp_nonnegative=True) for img in mag1_images]
    raw_mag1_arrays = [np.asarray(img.dataobj, dtype=np.float32) for img in clean_mag1_niftis]
    norm_mag1_arrays, _, _, _ = normalize_magnitudes(raw_mag1_arrays)
    norm_mag1_ants = [
        _nifti_to_ants(_build_nifti_3d(arr, src.affine, dtype=np.float32), work_dir=work_dir)
        for arr, src in zip(norm_mag1_arrays, clean_mag1_niftis)
    ]

    # N4 bias-corrected working copies drive rigid registration without coil-shading bias.
    n4_images = [_n4_correct_magnitude_internal(mag, work_dir=work_dir) for mag in clean_mag1_niftis]
    n4_norm_images = _normalize_ants_by_foreground(n4_images)

    # Pass 1: register each N4 magnitude1 to the medoid image.
    medoid_idx = select_medoid_index(clean_mag1_niftis)
    medoid_ants = n4_norm_images[medoid_idx]
    medoid_nii = clean_mag1_niftis[medoid_idx]
    medoid_affine = np.asarray(medoid_nii.affine, dtype=np.float64).copy()

    pull_matrices_lps: list[np.ndarray] = []
    centers_lps: list[np.ndarray] = []
    for idx, (rid, n4_img) in enumerate(zip(run_ids, n4_norm_images)):
        if idx == medoid_idx:
            pull_matrices_lps.append(np.eye(4, dtype=np.float64))
            continue
        tx_paths = _register_rigid(
            fixed=medoid_ants,
            moving=n4_img,
            outprefix=transforms_dir / f"pass1_{_safe_run_stem(idx, rid)}_",
            random_seed=random_seed,
        )
        mat_lps, center_lps = _read_rigid_lps_matrix(tx_paths[0])
        pull_matrices_lps.append(mat_lps)
        centers_lps.append(center_lps)

    if centers_lps:
        pivot_lps = np.mean(np.vstack(centers_lps), axis=0)
    else:
        medoid_ijk = (np.asarray(medoid_nii.shape[:3], dtype=np.float64) - 1.0) / 2.0
        pivot_ras = (medoid_affine @ np.append(medoid_ijk, 1.0))[:3]
        pivot_lps = _RAS_TO_LPS_3X3 @ pivot_ras

    # Unbias template pose to the SE(3) group mean around the medoid pivot.
    g_lps = _compute_mean_rigid_lps(pull_matrices_lps, pivot_lps)
    g_ras = _RAS_TO_LPS_4X4 @ g_lps @ _RAS_TO_LPS_4X4
    recentered_affine = g_ras @ medoid_affine

    bounds_local = _compute_aligned_union_bounds_local(
        clean_mag1_niftis,
        pull_matrices_lps,
        g_lps,
        recentered_affine,
    )
    pass1_affine, pass1_shape = build_oversampled_grid(
        recentered_affine,
        bounds_local,
        voxel_size=effective_voxel_size,
        pad_voxels=2,
    )
    pass1_grid_path = _save_nifti_3d(
        np.zeros(pass1_shape, dtype=np.float32),
        pass1_affine,
        work_dir / "pass1_grid.nii.gz",
    )
    pass1_grid_ants = ants.image_read(str(pass1_grid_path))

    g_inv_lps = np.linalg.inv(g_lps)
    pass1_tx_lists: list[list[str]] = []
    for idx, (rid, m_pull) in enumerate(zip(run_ids, pull_matrices_lps)):
        # Pull map from recentered template LPS to native run LPS: M_pull_k o G^{-1}.
        m_recentered = m_pull @ g_inv_lps
        tx_file = _write_rigid_lps_matrix(
            m_recentered,
            transforms_dir / f"pass1_recentered_{_safe_run_stem(idx, rid)}.mat",
        )
        pass1_tx_lists.append([str(tx_file)])

    pass1_template_arr = _coverage_weighted_average_ants(
        pass1_grid_ants,
        n4_norm_images,
        pass1_tx_lists,
    )
    pass1_template_path = _save_nifti_3d(
        pass1_template_arr,
        pass1_affine,
        work_dir / "pass1_template.nii.gz",
    )
    pass1_template_ants = ants.image_read(str(pass1_template_path))

    # Pass 2: rigidly register every native N4 magnitude1 directly to the unbiased Pass-1 template.
    t_k_tpl: dict[str, list[str]] = {}
    for idx, (rid, n4_img) in enumerate(zip(run_ids, n4_norm_images)):
        t_k_tpl[rid] = _register_rigid(
            fixed=pass1_template_ants,
            moving=n4_img,
            outprefix=transforms_dir / f"pass2_{_safe_run_stem(idx, rid)}_",
            random_seed=random_seed,
        )

    if ref_3d_info is not None:
        ref_3d_path, target_affine, target_shape = ref_3d_info
        pass2_n4_arr = _coverage_weighted_average_ants(
            pass1_grid_ants,
            n4_norm_images,
            [t_k_tpl[rid] for rid in run_ids],
        )
        pass2_n4_path = _save_nifti_3d(
            pass2_n4_arr,
            pass1_affine,
            work_dir / "pass2_n4_template.nii.gz",
        )
        pass2_n4_ants = ants.image_read(str(pass2_n4_path))
        target_grid_ants = ants.image_read(str(ref_3d_path))

        t_tpl2ref = _register_rigid(
            fixed=target_grid_ants,
            moving=pass2_n4_ants,
            outprefix=transforms_dir / "tpl2ref_",
            random_seed=random_seed,
        )
        # ANTs evaluates transformlist[0] on fixed points first: p_tpl = T_tpl2ref(p_ref), then p_k = T_k_tpl(p_tpl).
        transforms = {rid: [*t_tpl2ref, *t_k_tpl[rid]] for rid in run_ids}
        target_grid_path = ref_3d_path
    else:
        transforms = t_k_tpl
        target_grid_path = pass1_grid_path
        target_grid_ants = pass1_grid_ants
        target_affine = pass1_affine
        target_shape = pass1_shape

    mean_mag1_template = _coverage_weighted_average_ants(
        target_grid_ants,
        norm_mag1_ants,
        [transforms[rid] for rid in run_ids],
    )
    brain_mask = compute_foreground_mask(mean_mag1_template)

    return TemplateRegistrationResult(
        target_grid_path=target_grid_path,
        target_affine=target_affine,
        target_shape=target_shape,
        transforms=transforms,
        mean_mag1_template=mean_mag1_template,
        brain_mask=brain_mask,
    )

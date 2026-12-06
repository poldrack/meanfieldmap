"""Tests for unbiased rigid-body template registration, grid building, and reference alignment."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from meanfieldmap.phase import compute_foreground_mask
from meanfieldmap.registration import (
    TemplateRegistrationResult,
    build_oversampled_grid,
    build_unbiased_template_and_register,
    n4_correct_magnitude,
    resample_nifti_to_grid,
    select_medoid_index,
)


def _rotation_matrix_deg(rot_deg: tuple[float, float, float]) -> np.ndarray:
    rx, ry, rz = np.deg2rad(rot_deg)
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    mat_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    mat_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    mat_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return mat_z @ mat_y @ mat_x


def _eval_synthetic_brain_ras(
    coords_ras: np.ndarray,
    shift_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: float = 500.0,
    bias_strength: float = 0.15,
    bold_contrast: bool = False,
    noise_seed: int = 1,
) -> np.ndarray:
    """Evaluate a continuous asymmetric 3D brain phantom with Rician air noise at RAS coords."""
    rot = _rotation_matrix_deg(rot_deg)
    local = (coords_ras - np.asarray(shift_mm, dtype=np.float64)) @ rot  # inverse rigid: R^T (p - t)
    x = local[..., 0]
    y = local[..., 1]
    z = local[..., 2]

    r = np.sqrt((x / 22.0) ** 2 + (y / 25.0) ** 2 + (z / 20.0) ** 2)
    # Smooth partial-volume pial edge (~1.5 mm transition) avoids step-edge aliasing artifacts.
    weight_brain = 0.5 * (1.0 - np.tanh((r - 1.0) / 0.06))

    ventricle = np.exp(-(((x + 2.5) / 5.0) ** 2 + ((y - 3.5) / 6.0) ** 2 + (z / 7.0) ** 2))
    bright_lobe = np.exp(-(((x - 8.5) / 4.5) ** 2 + ((y + 6.0) / 5.0) ** 2 + ((z - 3.5) / 5.0) ** 2))
    post_lobe = np.exp(-(((x + 7.5) / 4.5) ** 2 + ((y + 7.5) / 4.5) ** 2 + ((z + 4.5) / 4.5) ** 2))

    base = scale * (0.65 + 0.35 * np.minimum(r, 1.0))
    if bold_contrast:
        signal = base * 0.7 + 160.0 * ventricle - 80.0 * bright_lobe + 120.0 * post_lobe
    else:
        signal = base - 210.0 * ventricle + 220.0 * bright_lobe + 170.0 * post_lobe

    bias = 1.0 + bias_strength * (x / 22.0) - 0.5 * bias_strength * (z / 20.0)
    brain_val = np.clip(signal * bias, 30.0, None)

    rng = np.random.default_rng(noise_seed)
    rician_bg = rng.uniform(2.0, 10.0, size=coords_ras.shape[:-1])
    return (weight_brain * brain_val + (1.0 - weight_brain) * rician_bg).astype(np.float32)


def _sample_brain_on_grid(
    shape: tuple[int, int, int],
    affine: np.ndarray,
    *,
    shift_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: float = 500.0,
    bias_strength: float = 0.15,
    bold_contrast: bool = False,
    noise_seed: int = 1,
) -> nib.Nifti1Image:
    ii, jj, kk = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    ijk = np.stack([ii, jj, kk], axis=-1).astype(np.float64)
    coords_ras = ijk @ affine[:3, :3].T + affine[:3, 3]
    data = _eval_synthetic_brain_ras(
        coords_ras,
        shift_mm=shift_mm,
        rot_deg=rot_deg,
        scale=scale,
        bias_strength=bias_strength,
        bold_contrast=bold_contrast,
        noise_seed=noise_seed,
    )
    img = nib.Nifti1Image(data, affine)
    img.set_qform(affine, code=1)
    img.set_sform(affine, code=1)
    return img


def make_shifted_synthetic_magnitudes(
    n_runs: int = 4,
    native_vox: tuple[float, float, float] = (2.0, 2.0, 3.5),
    shifts_mm: list[tuple[float, float, float]] | None = None,
    rots_deg: list[tuple[float, float, float]] | None = None,
) -> tuple[list[str], list[nib.Nifti1Image]]:
    shape = (36, 36, 24)
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = np.diag(native_vox)
    affine[:3, 3] = -0.5 * (np.asarray(shape) - 1.0) * np.asarray(native_vox)

    default_shifts = [
        (-4.0, 3.0, -3.5),
        (4.0, -4.0, 4.0),
        (-3.0, -3.5, 2.5),
        (3.5, 4.0, -2.5),
    ]
    default_rots = [
        (-4.0, 2.0, 3.5),
        (4.0, -3.0, -4.0),
        (-2.5, -4.0, 3.0),
        (3.0, 4.0, -3.0),
    ]
    shifts = shifts_mm if shifts_mm is not None else default_shifts[:n_runs]
    rots = rots_deg if rots_deg is not None else default_rots[:n_runs]

    run_ids = [f"ses-{idx + 1:02d}_run-01" for idx in range(n_runs)]
    mags = [
        _sample_brain_on_grid(
            shape,
            affine,
            shift_mm=shifts[idx],
            rot_deg=rots[idx],
            scale=450.0 + 40.0 * idx,
            bias_strength=0.15,
            noise_seed=100 + idx,
        )
        for idx in range(n_runs)
    ]
    return run_ids, mags


def make_4d_shifted_reference(
    tmp_path: Path,
    vox: float = 1.8,
    shift_mm: tuple[float, float, float] = (3.0, -2.0, 4.0),
    rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[Path, np.ndarray, tuple[int, int, int]]:
    shape_3d = (44, 44, 44)
    ref_affine = np.eye(4, dtype=np.float64)
    ref_affine[:3, :3] = np.diag([vox, vox, vox])
    ref_affine[:3, 3] = -0.5 * (np.asarray(shape_3d) - 1.0) * vox

    vol_3d = _sample_brain_on_grid(
        shape_3d,
        ref_affine,
        shift_mm=shift_mm,
        rot_deg=rot_deg,
        scale=350.0,
        bias_strength=0.05,
        bold_contrast=True,
        noise_seed=55,
    ).get_fdata(dtype=np.float32)

    rng = np.random.default_rng(77)
    data_4d = np.repeat(vol_3d[..., np.newaxis], 4, axis=3)
    for t in range(4):
        noise = rng.normal(0.0, 2.0, size=shape_3d).astype(np.float32)
        data_4d[..., t] = np.clip(data_4d[..., t] + noise, 1.0, None)

    ref_path = tmp_path / "ref_bold_4d.nii.gz"
    ref_img = nib.Nifti1Image(data_4d, ref_affine)
    ref_img.set_qform(ref_affine, code=1)
    ref_img.set_sform(ref_affine, code=1)
    nib.save(ref_img, ref_path)
    return ref_path, ref_affine, shape_3d


def test_unbiased_rigid_registration_recovers_shifted_and_rotated_volumes(tmp_path):
    run_ids, mags = make_shifted_synthetic_magnitudes(n_runs=4, native_vox=(2.0, 2.0, 3.5))
    res = build_unbiased_template_and_register(run_ids, mags, work_dir=tmp_path, voxel_size=1.5)
    assert isinstance(res, TemplateRegistrationResult)
    assert res.target_grid_path.exists()
    assert np.allclose(nib.affines.voxel_sizes(res.target_affine), [1.5, 1.5, 1.5], atol=1e-4)
    assert res.brain_mask.shape == res.target_shape
    assert res.mean_mag1_template.shape == res.target_shape
    assert res.brain_mask.sum() > 100
    assert set(res.transforms.keys()) == set(run_ids)

    for rid, mag in zip(run_ids, mags):
        warped = resample_nifti_to_grid(mag, res.target_grid_path, res.transforms[rid])
        corr = np.corrcoef(warped[res.brain_mask], res.mean_mag1_template[res.brain_mask])[0, 1]
        assert corr > 0.95


def test_unbiased_pose_recentering_places_template_at_mean_pose(tmp_path):
    # Medoid is at (0, 0, 0), while group mean shift is (+3.0, 0.0, 0.0).
    shifts = [(-2.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (13.0, 0.0, 0.0)]
    rots = [(0.0, 0.0, 0.0)] * 4
    run_ids, mags = make_shifted_synthetic_magnitudes(
        n_runs=4,
        native_vox=(2.0, 2.0, 3.0),
        shifts_mm=shifts,
        rots_deg=rots,
    )
    res = build_unbiased_template_and_register(run_ids, mags, work_dir=tmp_path, voxel_size=1.5)

    ijk = np.argwhere(res.brain_mask)
    com_ras = (res.target_affine @ np.append(ijk.mean(axis=0), 1.0))[:3]
    expected_mean_x = float(np.mean([s[0] for s in shifts]))  # +3.0 mm
    assert abs(com_ras[0] - expected_mean_x) < 1.0
    assert abs(com_ras[0] - expected_mean_x) < abs(com_ras[0] - 0.0)


def test_reference_4d_image_sets_exact_grid_and_registers_pose(tmp_path):
    run_ids, mags = make_shifted_synthetic_magnitudes(n_runs=3, native_vox=(2.0, 2.0, 3.5))
    ref_path, ref_affine, ref_shape_3d = make_4d_shifted_reference(
        tmp_path,
        vox=1.8,
        shift_mm=(3.0, -2.0, 4.0),
    )
    res = build_unbiased_template_and_register(
        run_ids,
        mags,
        work_dir=tmp_path,
        voxel_size=None,
        reference_path=ref_path,
    )
    assert res.target_shape == ref_shape_3d
    assert np.allclose(res.target_affine, ref_affine, atol=1e-4)

    ref_3d = nib.load(ref_path).get_fdata().mean(axis=3)
    ref_mask = compute_foreground_mask(ref_3d)
    dice = 2.0 * np.logical_and(res.brain_mask, ref_mask).sum() / (res.brain_mask.sum() + ref_mask.sum())
    assert dice > 0.90

    for rid, mag in zip(run_ids, mags):
        warped = resample_nifti_to_grid(mag, res.target_grid_path, res.transforms[rid])
        corr = np.corrcoef(warped[res.brain_mask], res.mean_mag1_template[res.brain_mask])[0, 1]
        assert corr > 0.95


def test_reference_3d_oblique_image_sets_exact_grid_and_registers(tmp_path):
    run_ids, mags = make_shifted_synthetic_magnitudes(n_runs=3, native_vox=(2.0, 2.0, 3.5))
    shape_3d = (40, 40, 38)
    rot = _rotation_matrix_deg((4.0, -3.0, 12.0))
    ref_affine = np.eye(4, dtype=np.float64)
    ref_affine[:3, :3] = rot @ np.diag([-2.0, 2.0, 2.0])  # LAS + oblique!
    ref_affine[:3, 3] = ref_affine[:3, :3] @ (-0.5 * (np.asarray(shape_3d) - 1.0))

    ref_3d = _sample_brain_on_grid(
        shape_3d,
        ref_affine,
        shift_mm=(2.5, 3.0, -2.0),
        rot_deg=(3.0, -2.0, 5.0),
        scale=400.0,
    )
    ref_path = tmp_path / "ref_3d_oblique.nii.gz"
    nib.save(ref_3d, ref_path)

    res = build_unbiased_template_and_register(run_ids, mags, work_dir=tmp_path, reference_path=ref_path)
    assert res.target_shape == shape_3d
    assert np.allclose(res.target_affine, ref_affine, atol=1e-4)

    ref_mask = compute_foreground_mask(ref_3d.get_fdata())
    dice = 2.0 * np.logical_and(res.brain_mask, ref_mask).sum() / (res.brain_mask.sum() + ref_mask.sum())
    assert dice > 0.85


def test_n4_correct_magnitude_reduces_shading_and_preserves_geometry():
    shape = (32, 32, 20)
    rot = _rotation_matrix_deg((0.0, 0.0, 15.0))
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = rot @ np.diag([-2.0, 2.0, 3.0])
    affine[:3, 3] = [32.0, -32.0, -30.0]

    ii, jj, kk = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    r2 = ((ii - 16.0) / 10.0) ** 2 + ((jj - 16.0) / 10.0) ** 2 + ((kk - 10.0) / 6.0) ** 2
    inside = r2 <= 1.0
    rng = np.random.default_rng(5)
    raw = rng.uniform(2.0, 8.0, size=shape).astype(np.float32)
    shading = 1.0 + 0.6 * (ii - 16.0) / 10.0
    raw[inside] = 500.0 * shading[inside]
    nii = nib.Nifti1Image(raw, affine)
    nii.set_qform(affine, code=1)
    nii.set_sform(affine, code=1)

    n4_ants = n4_correct_magnitude(nii)
    n4_arr = n4_ants.numpy()
    cv_before = np.std(raw[inside]) / np.mean(raw[inside])
    cv_after = np.std(n4_arr[inside]) / np.mean(n4_arr[inside])
    assert cv_after < 0.5 * cv_before
    assert n4_ants.shape == shape
    assert np.allclose(n4_ants.spacing, [2.0, 2.0, 3.0], atol=1e-4)


def test_select_medoid_index_picks_closest_to_coordinate_median():
    shape = (24, 24, 16)
    centers_xy = [(0.0, 0.0), (2.0, 1.0), (2.3, 0.2), (6.0, -3.0), (40.0, 20.0)]
    imgs = []
    for cx, cy in centers_xy:
        aff = np.eye(4, dtype=np.float64)
        aff[:3, 3] = np.array([cx, cy, 0.0]) - np.array([11.5, 11.5, 7.5])
        data = np.zeros(shape, dtype=np.float32)
        data[9:15, 9:15, 5:11] = 300.0
        imgs.append(nib.Nifti1Image(data, aff))
    # Coordinate-wise median center is (2.3, 0.2, 0.0), uniquely matching index 2.
    assert select_medoid_index(imgs) == 2

    with pytest.raises(ValueError):
        select_medoid_index([])


def test_build_oversampled_grid_oblique_las_and_padding():
    rot = _rotation_matrix_deg((0.0, 0.0, 20.0))
    ref_affine = np.eye(4, dtype=np.float64)
    ref_affine[:3, :3] = rot @ np.diag([-2.0, 2.0, 3.0])
    ref_affine[:3, 3] = [10.0, -10.0, -5.0]

    min_local = np.array([-20.0, -15.0, -12.0])
    max_local = np.array([22.0, 17.0, 14.0])
    vox = 1.25
    pad = 2
    grid_aff, grid_shape = build_oversampled_grid(ref_affine, (min_local, max_local), vox, pad_voxels=pad)

    assert np.allclose(nib.affines.voxel_sizes(grid_aff), [vox, vox, vox], atol=1e-6)
    dir_ref = ref_affine[:3, :3] / nib.affines.voxel_sizes(ref_affine)
    dir_grid = grid_aff[:3, :3] / nib.affines.voxel_sizes(grid_aff)
    assert np.allclose(dir_grid, dir_ref, atol=1e-6)

    # Check that padded min_local and max_local lie inside [0, shape-1] grid coordinates.
    p_min_ras = dir_ref @ (min_local - pad * vox)
    p_max_ras = dir_ref @ (max_local + pad * vox)
    ijk_min = np.linalg.solve(grid_aff[:3, :3], p_min_ras - grid_aff[:3, 3])
    ijk_max = np.linalg.solve(grid_aff[:3, :3], p_max_ras - grid_aff[:3, 3])
    assert np.all(ijk_min >= -1e-6)
    assert np.all(ijk_max <= np.asarray(grid_shape) - 1.0 + 1e-6)


def test_resample_nifti_to_grid_preserves_signed_values(tmp_path):
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    aff[:3, 3] = [-10.0, -10.0, -10.0]
    xx = np.linspace(-1.0, 1.0, 12, dtype=np.float32)[:, None, None]
    data = np.broadcast_to(xx, (12, 12, 12)).copy()
    src_img = nib.Nifti1Image(data, aff)

    grid_path = tmp_path / "grid.nii.gz"
    grid_aff = np.diag([1.0, 1.0, 1.0, 1.0])
    grid_aff[:3, 3] = [-8.0, -8.0, -8.0]
    nib.save(nib.Nifti1Image(np.zeros((16, 16, 16), dtype=np.float32), grid_aff), grid_path)

    resampled = resample_nifti_to_grid(src_img, grid_path, transformlist=[], interpolator="linear")
    assert resampled.shape == (16, 16, 16)
    assert resampled.dtype == np.float32
    assert resampled.min() < -0.5
    assert resampled.max() > 0.5


def test_registration_validation_errors_and_seed_restoration(tmp_path):
    import os
    import subprocess
    import sys

    import ants

    run_ids, mags = make_shifted_synthetic_magnitudes(n_runs=2)
    with pytest.raises(ValueError, match="length"):
        build_unbiased_template_and_register(["a"], mags, work_dir=tmp_path)
    with pytest.raises(ValueError, match="duplicate"):
        build_unbiased_template_and_register(["dup", "dup"], mags, work_dir=tmp_path)
    with pytest.raises(ValueError, match="voxel_size"):
        build_unbiased_template_and_register(run_ids, mags, work_dir=tmp_path, voxel_size=0.0)
    with pytest.raises(ValueError, match="voxel_size"):
        build_unbiased_template_and_register(run_ids, mags, work_dir=tmp_path, voxel_size=float("nan"))
    with pytest.raises(ValueError, match="voxel_size"):
        build_unbiased_template_and_register(run_ids, mags, work_dir=tmp_path, voxel_size=float("inf"))
    with pytest.raises(ValueError, match="voxel_size"):
        build_unbiased_template_and_register(run_ids, mags, work_dir=tmp_path, voxel_size=None)
    with pytest.raises(ValueError, match="voxel_size"):
        build_oversampled_grid(np.eye(4), (np.zeros(3), np.ones(3)), float("nan"))
    with pytest.raises(ValueError, match="finite"):
        build_oversampled_grid(np.eye(4), (np.array([np.nan, 0.0, 0.0]), np.ones(3)), 1.0)
    with pytest.raises(FileNotFoundError):
        build_unbiased_template_and_register(
            run_ids,
            mags,
            work_dir=tmp_path,
            reference_path=tmp_path / "does_not_exist.nii.gz",
        )

    prev_seed = ants.config._random_seed
    ants.config._random_seed = 999
    try:
        build_unbiased_template_and_register(
            run_ids, mags, work_dir=tmp_path / "seed_check", voxel_size=1.8, random_seed=42
        )
        assert ants.config._random_seed == 999
    finally:
        ants.config._random_seed = prev_seed

    # Verify bit-for-bit determinism when ITK thread count is pinned to 1 before ITK initialization.
    script = (
        "import pathlib, numpy as np\n"
        "from tests.test_registration import make_shifted_synthetic_magnitudes\n"
        "from meanfieldmap.registration import build_unbiased_template_and_register\n"
        f"wd = pathlib.Path({str(tmp_path)!r})\n"
        "run_ids, mags = make_shifted_synthetic_magnitudes(n_runs=2)\n"
        "ra = build_unbiased_template_and_register(run_ids, mags, work_dir=wd/'det_a', voxel_size=1.8, random_seed=42)\n"
        "rb = build_unbiased_template_and_register(run_ids, mags, work_dir=wd/'det_b', voxel_size=1.8, random_seed=42)\n"
        "assert ra.target_shape == rb.target_shape\n"
        "assert np.allclose(ra.target_affine, rb.target_affine, atol=1e-6)\n"
        "assert np.array_equal(ra.mean_mag1_template, rb.mean_mag1_template)\n"
    )
    env = dict(os.environ)
    env["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

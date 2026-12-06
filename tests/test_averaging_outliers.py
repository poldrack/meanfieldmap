"""Tests for wrap-free complex averaging, disk-backed cache, and 2-pass outlier detection."""

from __future__ import annotations

import logging
from pathlib import Path

import ants
import nibabel as nib
import numpy as np
import pytest
from sdcflows.utils.phasemanip import au2rads

from meanfieldmap.averaging import (
    AveragingResult,
    ResampledRunCache,
    align_global_phase_offsets,
    compute_final_averages,
    resample_runs_complex,
)
from meanfieldmap.models import FieldmapRun, RunMetrics
from meanfieldmap.outliers import detect_outliers
from meanfieldmap.phase import radians_to_phasediff_image


def _make_nifti(data: np.ndarray, affine: np.ndarray) -> nib.Nifti1Image:
    img = nib.Nifti1Image(data.astype(np.float32), affine)
    img.set_qform(affine, code=1)
    img.set_sform(affine, code=1)
    return img


def _write_translation_mat(path: Path, translation_lps: tuple[float, float, float]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tx = ants.create_ants_transform(
        transform_type="AffineTransform",
        precision="float",
        dimension=3,
        matrix=np.eye(3, dtype=np.float64),
        translation=np.asarray(translation_lps, dtype=np.float64),
        center=np.zeros(3, dtype=np.float64),
    )
    ants.write_transform(tx, str(path))
    return path


def _make_ellipsoid_mask(shape: tuple[int, int, int]) -> np.ndarray:
    zz, yy, xx = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    cz, cy, cx = (shape[0] - 1) / 2.0, (shape[1] - 1) / 2.0, (shape[2] - 1) / 2.0
    r2 = ((zz - cz) / (shape[0] * 0.32)) ** 2 + ((yy - cy) / (shape[1] * 0.34)) ** 2 + ((xx - cx) / (shape[2] * 0.34)) ** 2
    return r2 <= 1.0


def _make_structured_mag(shape: tuple[int, int, int], scale: float = 500.0) -> np.ndarray:
    zz, yy, xx = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    cz, cy, cx = (shape[0] - 1) / 2.0, (shape[1] - 1) / 2.0, (shape[2] - 1) / 2.0
    r = np.sqrt(
        ((zz - cz) / (shape[0] * 0.32)) ** 2
        + ((yy - cy) / (shape[1] * 0.34)) ** 2
        + ((xx - cx) / (shape[2] * 0.34)) ** 2
    )
    weight = 0.5 * (1.0 - np.tanh((r - 1.0) / 0.08))
    ventricle = np.exp(-(((zz - cz) / 3.0) ** 2 + ((yy - cy + 1.5) / 3.0) ** 2 + ((xx - cx) / 2.5) ** 2))
    lobe = np.exp(-(((zz - cz - 2.5) / 2.5) ** 2 + ((yy - cy - 2.0) / 2.5) ** 2 + ((xx - cx - 1.5) / 2.5) ** 2))
    brain_signal = scale * (0.65 + 0.35 * np.minimum(r, 1.0) - 0.30 * ventricle + 0.28 * lobe)
    return (weight * np.clip(brain_signal, 20.0, None) + (1.0 - weight) * 5.0).astype(np.float32)


def _make_fieldmap_run(
    run_dir: Path,
    run_id: str,
    session: str,
    run_label: str | None,
    mag1_data: np.ndarray,
    phase_data: np.ndarray,
    affine: np.ndarray,
    mag2_data: np.ndarray | None = None,
    delta_te: float = 0.00102,
) -> FieldmapRun:
    run_dir.mkdir(parents=True, exist_ok=True)
    stem = f"sub-01_ses-{session}" + (f"_run-{run_label}" if run_label else "")
    pd_path = run_dir / f"{stem}_phasediff.nii.gz"
    pd_json = run_dir / f"{stem}_phasediff.json"
    m1_path = run_dir / f"{stem}_magnitude1.nii.gz"
    m1_json = run_dir / f"{stem}_magnitude1.json"
    nib.save(_make_nifti(phase_data, affine), pd_path)
    nib.save(_make_nifti(mag1_data, affine), m1_path)
    pd_json.write_text("{}\n")
    m1_json.write_text("{}\n")

    m2_path: Path | None = None
    m2_json: Path | None = None
    m2_meta = None
    if mag2_data is not None:
        m2_path = run_dir / f"{stem}_magnitude2.nii.gz"
        m2_json = run_dir / f"{stem}_magnitude2.json"
        nib.save(_make_nifti(mag2_data, affine), m2_path)
        m2_json.write_text("{}\n")
        m2_meta = {"EchoTime": 0.00408 + delta_te}

    return FieldmapRun(
        run_id=run_id,
        session=session,
        run=run_label,
        phasediff_path=pd_path,
        phasediff_json_path=pd_json,
        magnitude1_path=m1_path,
        magnitude1_json_path=m1_json,
        magnitude2_path=m2_path,
        magnitude2_json_path=m2_json,
        echo_time1=0.00408,
        echo_time2=0.00408 + delta_te,
        delta_te=delta_te,
        metadata={"EchoTime1": 0.00408, "EchoTime2": 0.00408 + delta_te},
        mag1_metadata={"EchoTime": 0.00408},
        mag2_metadata=m2_meta,
    )


def _eval_mag_at_coords(coords_ras: np.ndarray, scale: float = 500.0) -> np.ndarray:
    x, y, z = coords_ras[..., 0], coords_ras[..., 1], coords_ras[..., 2]
    r = np.sqrt((x / 16.0) ** 2 + (y / 17.0) ** 2 + (z / 13.0) ** 2)
    weight = 0.5 * (1.0 - np.tanh((r - 1.0) / 0.07))
    ventricle = np.exp(-(((x + 1.5) / 4.0) ** 2 + ((y - 2.5) / 4.5) ** 2 + (z / 5.0) ** 2))
    lobe = np.exp(-(((x - 5.5) / 3.5) ** 2 + ((y + 4.0) / 4.0) ** 2 + ((z - 2.5) / 4.0) ** 2))
    brain_signal = scale * (0.65 + 0.35 * np.minimum(r, 1.0) - 0.30 * ventricle + 0.28 * lobe)
    return (weight * np.clip(brain_signal, 20.0, None) + (1.0 - weight) * 5.0).astype(np.float32)


def _eval_ramped_phase_at_coords(coords_ras: np.ndarray) -> np.ndarray:
    # Linear phase ramp spanning ~[-1.8*pi, +1.8*pi] across [-16, +16] mm brain radius.
    x, y, z = coords_ras[..., 0], coords_ras[..., 1], coords_ras[..., 2]
    return (0.28 * x + 0.14 * y + 0.11 * z).astype(np.float64)


def test_complex_averaging_preserves_phase_across_pi_wrap_and_random_offsets(tmp_path):
    shape = (24, 24, 20)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [-23.0, -23.0, -19.0]

    grid_path = tmp_path / "target_grid.nii.gz"
    nib.save(_make_nifti(np.zeros(shape, dtype=np.float32), affine), grid_path)

    ii, jj, kk = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    target_ras = np.stack([ii, jj, kk], axis=-1) @ affine[:3, :3].T + affine[:3, 3]
    true_unwrapped = _eval_ramped_phase_at_coords(target_ras)
    true_wrapped = np.angle(np.exp(1j * true_unwrapped)).astype(np.float32)
    target_mag = _eval_mag_at_coords(target_ras)
    brain_mask = target_mag > 150.0
    assert brain_mask.sum() > 500
    assert true_unwrapped[brain_mask].min() < -1.5 * np.pi
    assert true_unwrapped[brain_mask].max() > 1.5 * np.pi

    rng = np.random.default_rng(2026)
    offsets_true = [-2.7, -1.1, 0.2, 1.4, 2.5, -0.6]
    # Sub-voxel shifts force interpolation across the +-pi wrap lines during resampling.
    shifts_ras = [
        (0.0, 0.0, 0.0),
        (0.8, -0.6, 0.5),
        (-0.7, 0.9, -0.4),
        (0.5, 0.7, -0.6),
        (-0.9, -0.5, 0.7),
        (0.6, -0.8, -0.5),
    ]

    runs: list[FieldmapRun] = []
    norm_mag1: list[np.ndarray] = []
    norm_mag2: list[np.ndarray | None] = []
    phase_rad: list[np.ndarray] = []
    transforms: dict[str, list[str]] = {}

    for idx, (theta_k, shift) in enumerate(zip(offsets_true, shifts_ras)):
        run_id = f"ses-{idx + 1:02d}_run-01"
        native_aff = affine.copy()
        native_aff[:3, 3] = affine[:3, 3] + np.asarray(shift)
        native_ras = np.stack([ii, jj, kk], axis=-1) @ native_aff[:3, :3].T + native_aff[:3, 3]
        if idx == 5:
            # Also exercise an explicit ITK .mat pull transform (RAS shift -> LPS translation).
            tx_file = _write_translation_mat(
                tmp_path / "tx" / f"{run_id}.mat",
                (shift[0], shift[1], -shift[2]),
            )
            # Sample native array at shifted affine without header shift, letting the .mat align it.
            run_affine = affine.copy()
            tx_list = [str(tx_file)]
        else:
            run_affine = native_aff
            tx_list = []

        m1 = _eval_mag_at_coords(native_ras)
        m1 += rng.normal(0.0, 1.5, size=shape).astype(np.float32)
        m1 = np.clip(m1, 0.0, None)
        ph_unwrapped = _eval_ramped_phase_at_coords(native_ras) + theta_k + rng.normal(0.0, 0.03, size=shape)
        ph_wrapped = np.angle(np.exp(1j * ph_unwrapped)).astype(np.float32)

        run = _make_fieldmap_run(
            tmp_path / "bids" / f"ses-{idx + 1:02d}",
            run_id=run_id,
            session=f"{idx + 1:02d}",
            run_label="01",
            mag1_data=m1,
            phase_data=ph_wrapped,
            affine=run_affine,
        )
        runs.append(run)
        norm_mag1.append(m1)
        norm_mag2.append(None)
        phase_rad.append(ph_wrapped)
        transforms[run_id] = tx_list

    work_dir = tmp_path / "work"
    cache = resample_runs_complex(runs, norm_mag1, norm_mag2, phase_rad, grid_path, transforms, work_dir)
    assert isinstance(cache, ResampledRunCache)
    assert (work_dir / "resampled").is_dir()
    assert list((work_dir / "resampled").glob("*.npz"))

    offsets = align_global_phase_offsets(cache, brain_mask)
    assert set(offsets.keys()) == {r.run_id for r in runs}

    avg = compute_final_averages(cache, [r.run_id for r in runs], offsets, brain_mask=brain_mask)
    assert isinstance(avg, AveragingResult)
    assert avg.mean_mag2 is None
    assert avg.mag2_omitted_reason is None

    # Remove arbitrary constant global phase offset before checking circular RMSE across +-pi wraps.
    est = avg.mean_phase_rad[brain_mask]
    ref = true_wrapped[brain_mask]
    global_c = float(np.angle(np.sum(np.exp(1j * (est - ref)))))
    circ_err = np.angle(np.exp(1j * (est - ref - global_c)))
    circ_rmse = float(np.sqrt(np.mean(circ_err ** 2)))
    assert circ_rmse < 0.05


def test_small_non_wrapping_field_centered_by_compute_final_averages_roundtrips_through_au2rads(tmp_path):
    shape = (24, 24, 20)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [-23.0, -23.0, -19.0]
    grid_path = tmp_path / "target_grid.nii.gz"
    nib.save(_make_nifti(np.zeros(shape, dtype=np.float32), affine), grid_path)

    zz, yy, xx = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    mag_base = _make_structured_mag(shape)
    brain_mask = _make_ellipsoid_mask(shape)

    # Small non-wrapping field (~1.1 rad span) shifted well away from 0 and +-pi (inside [1.1, 2.3]).
    true_rel_field = (
        0.023 * (zz - 11.5)
        + 0.017 * (yy - 11.5)
        + 0.011 * (xx - 9.5)
        + 0.0008 * ((zz - 11.5) ** 2)
    ).astype(np.float32)
    base_offset = 1.60

    rng = np.random.default_rng(77)
    runs: list[FieldmapRun] = []
    norm_mag1: list[np.ndarray] = []
    norm_mag2: list[np.ndarray | None] = []
    phase_rad: list[np.ndarray] = []
    transforms: dict[str, list[str]] = {}

    for idx in range(4):
        run_id = f"ses-{idx + 1:02d}_run-01"
        m1 = np.clip(mag_base + rng.normal(0.0, 1.0, size=shape).astype(np.float32), 0.0, None)
        ph = np.angle(np.exp(1j * (true_rel_field + base_offset + 0.1 * idx))).astype(np.float32)
        run = _make_fieldmap_run(
            tmp_path / "bids" / f"ses-{idx + 1:02d}",
            run_id=run_id,
            session=f"{idx + 1:02d}",
            run_label="01",
            mag1_data=m1,
            phase_data=ph,
            affine=affine,
        )
        runs.append(run)
        norm_mag1.append(m1)
        norm_mag2.append(None)
        phase_rad.append(ph)
        transforms[run_id] = []

    cache = resample_runs_complex(runs, norm_mag1, norm_mag2, phase_rad, grid_path, transforms, tmp_path / "work")
    inlier_ids = [r.run_id for r in runs]
    offsets = align_global_phase_offsets(cache, brain_mask)
    avg = compute_final_averages(cache, inlier_ids, offsets, brain_mask=brain_mask)

    ref_mask = brain_mask & avg.valid_mask
    centered_vals = avg.mean_phase_rad[ref_mask]
    # Global phase offset must be centered near 0 rad so positive & negative values cross 0.
    assert abs(float(np.angle(np.sum(np.exp(1j * centered_vals))))) < 0.05
    assert centered_vals.min() < -0.1 and centered_vals.max() > 0.1

    out_img = radians_to_phasediff_image(avg.mean_phase_rad, affine, valid_mask=avg.valid_mask)
    out_path = tmp_path / "centered_phasediff.nii.gz"
    nib.save(out_img, out_path)

    au_dir = tmp_path / "au"
    au_dir.mkdir()
    au_path = au2rads(str(out_path), newpath=str(au_dir))
    au_data = nib.load(au_path).get_fdata(dtype=np.float32)
    au_wrapped = np.angle(np.exp(1j * au_data)).astype(np.float32)

    global_c = float(np.angle(np.sum(np.exp(1j * (au_wrapped[ref_mask] - true_rel_field[ref_mask])))))
    err = np.abs(np.angle(np.exp(1j * (au_wrapped[ref_mask] - true_rel_field[ref_mask] - global_c))))
    assert float(np.max(err)) < 1e-3


def test_outlier_detection_flags_phase_corrupted_mag_corrupted_and_clipped_fov_runs(tmp_path):
    shape = (24, 24, 20)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [-23.0, -23.0, -19.0]
    grid_path = tmp_path / "target_grid.nii.gz"
    nib.save(_make_nifti(np.zeros(shape, dtype=np.float32), affine), grid_path)

    zz, yy, xx = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    mag_base = _make_structured_mag(shape)
    brain_mask = _make_ellipsoid_mask(shape)
    phase_base = (0.18 * (zz - 11.5) + 0.12 * (yy - 11.5) + 0.09 * (xx - 9.5)).astype(np.float32)

    rng = np.random.default_rng(42)
    runs: list[FieldmapRun] = []
    norm_mag1: list[np.ndarray] = []
    norm_mag2: list[np.ndarray | None] = []
    phase_rad: list[np.ndarray] = []
    transforms: dict[str, list[str]] = {}

    for idx in range(8):
        run_id = f"clean_{idx:02d}"
        m1 = np.clip(mag_base + rng.normal(0.0, 3.0, size=shape).astype(np.float32), 0.0, None)
        ph = np.angle(np.exp(1j * (phase_base + 0.25 * idx + rng.normal(0.0, 0.03, size=shape)))).astype(np.float32)
        runs.append(
            _make_fieldmap_run(
                tmp_path / "bids" / run_id,
                run_id=run_id,
                session=f"{idx + 1:02d}",
                run_label="01",
                mag1_data=m1,
                phase_data=ph,
                affine=affine,
            )
        )
        norm_mag1.append(m1)
        norm_mag2.append(None)
        phase_rad.append(ph)
        transforms[run_id] = []

    # Outlier 1: phase-corrupted run (normal magnitude, severe phase noise inside brain)
    bad_phase_vals = np.angle(np.exp(1j * (phase_base + rng.uniform(-np.pi, np.pi, size=shape)))).astype(np.float32)
    runs.append(
        _make_fieldmap_run(
            tmp_path / "bids" / "bad_phase",
            run_id="bad_phase",
            session="09",
            run_label="01",
            mag1_data=mag_base,
            phase_data=bad_phase_vals,
            affine=affine,
        )
    )
    norm_mag1.append(mag_base)
    norm_mag2.append(None)
    phase_rad.append(bad_phase_vals)
    transforms["bad_phase"] = []

    # Outlier 2: magnitude-corrupted run (uncorrelated magnitude texture)
    bad_mag_vals = rng.uniform(50.0, 600.0, size=shape).astype(np.float32)
    runs.append(
        _make_fieldmap_run(
            tmp_path / "bids" / "bad_mag",
            run_id="bad_mag",
            session="10",
            run_label="01",
            mag1_data=bad_mag_vals,
            phase_data=np.angle(np.exp(1j * phase_base)).astype(np.float32),
            affine=affine,
        )
    )
    norm_mag1.append(bad_mag_vals)
    norm_mag2.append(None)
    phase_rad.append(np.angle(np.exp(1j * phase_base)).astype(np.float32))
    transforms["bad_mag"] = []

    # Outlier 3: clipped-FOV run (smaller native slab covering < 65% of brain_mask)
    clipped_aff = affine.copy()
    clipped_aff[2, 3] = affine[2, 3] + 6 * 2.0  # covers z indices 6..13 only
    clipped_mag = mag_base[:, :, 6:14].copy()
    clipped_phase = np.angle(np.exp(1j * phase_base[:, :, 6:14])).astype(np.float32)
    runs.append(
        _make_fieldmap_run(
            tmp_path / "bids" / "bad_fov",
            run_id="bad_fov",
            session="11",
            run_label="01",
            mag1_data=clipped_mag,
            phase_data=clipped_phase,
            affine=clipped_aff,
        )
    )
    norm_mag1.append(clipped_mag)
    norm_mag2.append(None)
    phase_rad.append(clipped_phase)
    transforms["bad_fov"] = []

    cache = resample_runs_complex(runs, norm_mag1, norm_mag2, phase_rad, grid_path, transforms, tmp_path / "work")
    metrics, offsets = detect_outliers(runs, cache, brain_mask)

    assert len(metrics) == len(runs)
    assert all(isinstance(m, RunMetrics) for m in metrics)
    by_id = {m.run_id: m for m in metrics}
    assert by_id["bad_phase"].status == "outlier" and "phase" in by_id["bad_phase"].reason
    assert by_id["bad_mag"].status == "outlier" and "mag" in by_id["bad_mag"].reason
    assert by_id["bad_fov"].status == "outlier" and "fov" in by_id["bad_fov"].reason
    assert sum(m.status == "included" for m in metrics) == 8
    assert set(offsets.keys()) == {f"clean_{idx:02d}" for idx in range(8)}
    for idx in range(8):
        assert by_id[f"clean_{idx:02d}"].reason == ""


def test_two_pass_outlier_detection_catches_masked_secondary_outlier(tmp_path):
    # Test that Pass 2 catches a moderate secondary outlier that Pass 1 misses when severe outliers inflate MAD.
    shape = (20, 20, 16)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [-19.0, -19.0, -15.0]
    grid_path = tmp_path / "target_grid.nii.gz"
    nib.save(_make_nifti(np.zeros(shape, dtype=np.float32), affine), grid_path)

    zz, yy, xx = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    mag_base = _make_structured_mag(shape)
    brain_mask = _make_ellipsoid_mask(shape)
    phase_base = (0.15 * (zz - 9.5) + 0.10 * (yy - 9.5)).astype(np.float32)

    rng = np.random.default_rng(101)
    runs: list[FieldmapRun] = []
    norm_mag1: list[np.ndarray] = []
    norm_mag2: list[np.ndarray | None] = []
    phase_rad: list[np.ndarray] = []
    transforms: dict[str, list[str]] = {}

    # 4 clean runs with distinct small phase noise spread (~0.018..0.025 rad)
    for idx, sigma in enumerate([0.018, 0.019, 0.023, 0.024]):
        run_id = f"clean_{idx:02d}"
        ph = np.angle(np.exp(1j * (phase_base + rng.normal(0.0, sigma, size=shape)))).astype(np.float32)
        runs.append(_make_fieldmap_run(tmp_path / "bids" / run_id, run_id, f"{idx + 1:02d}", "01", mag_base, ph, affine))
        norm_mag1.append(mag_base)
        norm_mag2.append(None)
        phase_rad.append(ph)
        transforms[run_id] = []

    # 1 secondary moderate outlier: ~0.048 rad excess noise (masked in Pass 1 when severe outliers inflate MAD, caught in Pass 2)
    ph_sec = np.angle(np.exp(1j * (phase_base + rng.normal(0.0, 0.048, size=shape)))).astype(np.float32)
    runs.append(_make_fieldmap_run(tmp_path / "bids" / "sec", "secondary_bad", "05", "01", mag_base, ph_sec, affine))
    norm_mag1.append(mag_base)
    norm_mag2.append(None)
    phase_rad.append(ph_sec)
    transforms["secondary_bad"] = []

    # 2 severe phase outliers that pull Pass-1 median/MAD upward enough to mask secondary_bad in Pass 1
    for j in range(2):
        rid = f"severe_{j:02d}"
        ph_sev = np.angle(np.exp(1j * (phase_base + rng.uniform(-np.pi, np.pi, size=shape)))).astype(np.float32)
        runs.append(_make_fieldmap_run(tmp_path / "bids" / rid, rid, f"{6 + j:02d}", "01", mag_base, ph_sev, affine))
        norm_mag1.append(mag_base)
        norm_mag2.append(None)
        phase_rad.append(ph_sev)
        transforms[rid] = []

    cache = resample_runs_complex(runs, norm_mag1, norm_mag2, phase_rad, grid_path, transforms, tmp_path / "work")
    metrics, offsets = detect_outliers(runs, cache, brain_mask)
    by_id = {m.run_id: m for m in metrics}

    assert by_id["severe_00"].status == "outlier"
    assert by_id["severe_01"].status == "outlier"
    assert by_id["secondary_bad"].status == "outlier" and "phase" in by_id["secondary_bad"].reason
    assert sum(m.status == "included" for m in metrics) == 4
    assert set(offsets.keys()) == {f"clean_{idx:02d}" for idx in range(4)}


def test_zero_mad_near_identical_runs_produces_no_false_outliers(tmp_path):
    shape = (20, 20, 16)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [-19.0, -19.0, -15.0]
    grid_path = tmp_path / "target_grid.nii.gz"
    nib.save(_make_nifti(np.zeros(shape, dtype=np.float32), affine), grid_path)

    zz, yy, _ = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    mag_base = _make_structured_mag(shape)
    brain_mask = _make_ellipsoid_mask(shape)
    phase_base = (0.15 * (zz - 9.5) + 0.10 * (yy - 9.5)).astype(np.float32)

    rng = np.random.default_rng(7)
    runs: list[FieldmapRun] = []
    norm_mag1: list[np.ndarray] = []
    norm_mag2: list[np.ndarray | None] = []
    phase_rad: list[np.ndarray] = []
    transforms: dict[str, list[str]] = {}

    for idx in range(6):
        run_id = f"ident_{idx:02d}"
        m1 = np.clip(mag_base + rng.normal(0.0, 1e-4, size=shape).astype(np.float32), 0.0, None)
        ph = np.angle(np.exp(1j * (phase_base + rng.normal(0.0, 1e-6, size=shape)))).astype(np.float32)
        runs.append(_make_fieldmap_run(tmp_path / "bids" / run_id, run_id, f"{idx + 1:02d}", "01", m1, ph, affine))
        norm_mag1.append(m1)
        norm_mag2.append(None)
        phase_rad.append(ph)
        transforms[run_id] = []

    cache = resample_runs_complex(runs, norm_mag1, norm_mag2, phase_rad, grid_path, transforms, tmp_path / "work")
    metrics, _ = detect_outliers(runs, cache, brain_mask)
    assert all(m.status == "included" for m in metrics)
    assert all(np.isfinite(m.mag_z) and np.isfinite(m.phase_z) for m in metrics)


def test_shared_support_mask_and_partial_magnitude2_among_inliers(tmp_path, caplog):
    shape = (24, 24, 16)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [-23.0, -23.0, -15.0]
    grid_path = tmp_path / "target_grid.nii.gz"
    nib.save(_make_nifti(np.zeros(shape, dtype=np.float32), affine), grid_path)

    zz, yy, xx = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    mag_base = _make_structured_mag(shape)
    brain_mask = _make_ellipsoid_mask(shape)
    phase_base = np.angle(np.exp(1j * (0.12 * (zz - 11.5) + 0.08 * (yy - 11.5)))).astype(np.float32)

    # 3 inliers with shifted slab z-ranges so coverage_weight spans 0, 1, 2, 3, and only 2 have magnitude2.
    slab_specs = [
        ("inlier_0", 0, 13, True),   # z in [0, 13)
        ("inlier_1", 2, 15, True),   # z in [2, 15)
        ("inlier_2", 3, 16, False),  # z in [3, 16), missing magnitude2
    ]

    runs: list[FieldmapRun] = []
    norm_mag1: list[np.ndarray] = []
    norm_mag2: list[np.ndarray | None] = []
    phase_rad: list[np.ndarray] = []
    transforms: dict[str, list[str]] = {}

    for idx, (rid, z0, z1, has_m2) in enumerate(slab_specs):
        slab_aff = affine.copy()
        slab_aff[2, 3] = affine[2, 3] + z0 * 2.0
        m1 = mag_base[:, :, z0:z1].copy()
        m2 = (m1 * 0.72).astype(np.float32) if has_m2 else None
        ph = phase_base[:, :, z0:z1].copy()
        runs.append(_make_fieldmap_run(tmp_path / "bids" / rid, rid, f"{idx + 1:02d}", "01", m1, ph, slab_aff, mag2_data=m2))
        norm_mag1.append(m1)
        norm_mag2.append(m2)
        phase_rad.append(ph)
        transforms[rid] = []

    cache = resample_runs_complex(runs, norm_mag1, norm_mag2, phase_rad, grid_path, transforms, tmp_path / "work_partial")
    inlier_ids = [r.run_id for r in runs]
    offsets = {rid: 0.0 for rid in inlier_ids}

    with caplog.at_level(logging.WARNING):
        avg = compute_final_averages(cache, inlier_ids, offsets, min_coverage_fraction=0.5, brain_mask=brain_mask)

    assert avg.mean_mag2 is None
    assert avg.mag2_omitted_reason is not None
    assert "inlier_2" in avg.mag2_omitted_reason
    assert "magnitude2" in caplog.text.lower()
    assert np.all(avg.mean_mag1[~avg.valid_mask] == 0.0)
    assert np.all(avg.mean_phase_rad[~avg.valid_mask] == 0.0)
    assert np.array_equal(avg.valid_mask, avg.coverage_weight >= max(0.5, 0.5 * len(inlier_ids)))
    # Slices z=0,1 have coverage <= 1 (< 1.5), slices z=2..14 have coverage >= 2 (>= 1.5).
    assert not avg.valid_mask[:, :, 0].any()
    assert avg.valid_mask[:, :, 5].all()

    # Now verify Review Focus #3: if only a REJECTED outlier lacks magnitude2, inliers still produce mean_mag2.
    bad_mag = np.random.default_rng(9).uniform(10.0, 500.0, size=shape).astype(np.float32)
    runs_with_outlier = [
        _make_fieldmap_run(tmp_path / "bids2" / "r0", "r0", "01", "01", mag_base, phase_base, affine, mag2_data=mag_base * 0.7),
        _make_fieldmap_run(tmp_path / "bids2" / "r1", "r1", "02", "01", mag_base, phase_base, affine, mag2_data=mag_base * 0.7),
        _make_fieldmap_run(tmp_path / "bids2" / "r2", "r2", "03", "01", mag_base, phase_base, affine, mag2_data=mag_base * 0.7),
        _make_fieldmap_run(tmp_path / "bids2" / "r_bad", "r_bad", "04", "01", bad_mag, phase_base, affine, mag2_data=None),
    ]
    cache2 = resample_runs_complex(
        runs_with_outlier,
        [mag_base, mag_base, mag_base, bad_mag],
        [mag_base * 0.7, mag_base * 0.7, mag_base * 0.7, None],
        [phase_base, phase_base, phase_base, phase_base],
        grid_path,
        {r.run_id: [] for r in runs_with_outlier},
        tmp_path / "work_outlier_no_m2",
    )
    metrics2, offsets2 = detect_outliers(runs_with_outlier, cache2, brain_mask)
    surviving = [m.run_id for m in metrics2 if m.status == "included"]
    assert surviving == ["r0", "r1", "r2"]
    avg2 = compute_final_averages(cache2, surviving, offsets2, brain_mask=brain_mask)
    assert avg2.mean_mag2 is not None
    assert avg2.mag2_omitted_reason is None
    assert np.all(avg2.mean_mag2[~avg2.valid_mask] == 0.0)


def test_disable_filter_min_inliers_and_cache_accessors(tmp_path):
    shape = (18, 18, 14)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [-17.0, -17.0, -13.0]
    grid_path = tmp_path / "target_grid.nii.gz"
    nib.save(_make_nifti(np.zeros(shape, dtype=np.float32), affine), grid_path)

    zz, yy, _ = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    mag_base = _make_structured_mag(shape)
    brain_mask = _make_ellipsoid_mask(shape)
    phase_base = np.angle(np.exp(1j * (0.14 * (zz - 8.5) + 0.09 * (yy - 8.5)))).astype(np.float32)

    rng = np.random.default_rng(13)
    bad_mag = rng.uniform(20.0, 500.0, size=shape).astype(np.float32)
    bad_phase = np.angle(np.exp(1j * rng.uniform(-np.pi, np.pi, size=shape))).astype(np.float32)

    runs = [
        _make_fieldmap_run(tmp_path / "bids" / "r0", "r0", "01", "01", mag_base, phase_base, affine),
        _make_fieldmap_run(tmp_path / "bids" / "r1", "r1", "02", "01", bad_mag, bad_phase, affine),
        _make_fieldmap_run(tmp_path / "bids" / "r2", "r2", "03", "01", bad_mag * 0.5, bad_phase, affine),
    ]
    cache = resample_runs_complex(
        runs,
        [mag_base, bad_mag, bad_mag * 0.5],
        [None, None, None],
        [phase_base, bad_phase, bad_phase],
        grid_path,
        {r.run_id: [] for r in runs},
        tmp_path / "work",
    )

    # Verify disk-backed cache accessors
    assert cache.run_ids == ["r0", "r1", "r2"]
    assert cache.target_shape == shape
    assert cache.load_mag1("r0").shape == shape
    assert cache.load_mag2("r0") is None
    re_arr, im_arr = cache.load_complex("r0")
    assert re_arr.dtype == np.float32 and im_arr.dtype == np.float32
    assert cache.load_phase("r0").shape == shape
    assert cache.load_valid_fov("r0").shape == shape
    assert cache.load_run("r0").mag1.shape == shape

    # disable_filter keeps all runs as "included" with reason=""
    metrics_disabled, offsets_disabled = detect_outliers(runs, cache, brain_mask, disable_filter=True)
    assert all(m.status == "included" and m.reason == "" for m in metrics_disabled)
    assert set(offsets_disabled.keys()) == {"r0", "r1", "r2"}

    # With filter enabled, fewer than min_inliers=3 surviving raises RuntimeError mentioning QC metrics
    with pytest.raises(RuntimeError, match=r"(inlier|mag_corr|phase_z|fov_overlap)"):
        detect_outliers(runs, cache, brain_mask, min_inliers=3)

    # All-uncorrelated runs must still fail even with min_inliers=2
    uncorr_runs = [
        _make_fieldmap_run(
            tmp_path / "bids_bad" / f"u{k}",
            f"u{k}",
            f"{k + 1:02d}",
            "01",
            rng.uniform(20.0, 500.0, size=shape).astype(np.float32),
            phase_base,
            affine,
        )
        for k in range(3)
    ]
    uncorr_m1 = [nib.load(r.magnitude1_path).get_fdata(dtype=np.float32) for r in uncorr_runs]
    uncorr_cache = resample_runs_complex(
        uncorr_runs,
        uncorr_m1,
        [None, None, None],
        [phase_base, phase_base, phase_base],
        grid_path,
        {r.run_id: [] for r in uncorr_runs},
        tmp_path / "work_uncorr",
    )
    with pytest.raises(RuntimeError, match=r"(inlier|mag_corr)"):
        detect_outliers(uncorr_runs, uncorr_cache, brain_mask, min_inliers=2)

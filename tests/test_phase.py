"""Tests for phase conversion, verified encoding, foreground masking, and magnitude normalization."""

from __future__ import annotations

import nibabel as nib
import numpy as np
import pytest
from sdcflows.utils.phasemanip import au2rads

from meanfieldmap.phase import (
    compute_foreground_mask,
    normalize_magnitudes,
    phasediff_to_radians,
    radians_to_phasediff_image,
)


def test_siemens_scaled_phasediff_roundtrip_via_au2rads(tmp_path):
    # Siemens NSD-like encoding: raw int16 0..4094 with scl_slope=2.0, scl_inter=-4096.0 -> [-4096, +4092]
    true_rad = np.linspace(-np.pi + 0.01, np.pi - 0.01, 16 * 16 * 8, dtype=np.float32).reshape(16, 16, 8)
    raw = np.round((true_rad / np.pi * 4096.0 + 4096.0) / 2.0).astype(np.int16)
    img = nib.Nifti1Image(raw, np.eye(4))
    img.header.set_slope_inter(2.0, -4096.0)
    in_path = tmp_path / "in_phasediff.nii.gz"
    nib.save(img, in_path)

    rad, _ = phasediff_to_radians(in_path)
    diff = np.angle(np.exp(1j * (rad - true_rad)))
    assert np.max(np.abs(diff)) < 2e-3

    out_img = radians_to_phasediff_image(rad, np.eye(4))
    out_path = tmp_path / "out_phasediff.nii.gz"
    nib.save(out_img, out_path)

    roundtrip_rad, _ = phasediff_to_radians(out_path)
    rt_diff = np.angle(np.exp(1j * (roundtrip_rad - rad)))
    assert np.max(np.abs(rt_diff)) < 1e-3


def test_output_phasediff_roundtrips_directly_through_sdcflows_au2rads(tmp_path):
    zz, yy, xx = np.mgrid[0:32, 0:32, 0:24]
    r2 = ((zz - 16.0) / 11.0) ** 2 + ((yy - 16.0) / 11.0) ** 2 + ((xx - 12.0) / 8.0) ** 2
    valid_mask = r2 <= 1.0
    # Smooth field crossing both 0 and +-pi wrap boundaries inside the brain mask.
    raw_phase = (
        (zz - 16.0) * 0.371 + (yy - 16.0) * 0.283 + (xx - 12.0) * 0.197 + 0.0013 * ((zz - 16.0) ** 2)
    )
    true_rad = np.angle(np.exp(1j * raw_phase)).astype(np.float32)

    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    affine[:3, 3] = [-12.0, -12.0, -8.0]
    out_img = radians_to_phasediff_image(true_rad, affine, valid_mask=valid_mask)
    assert out_img.header["qform_code"] == 1
    assert out_img.header["sform_code"] == 1
    assert np.allclose(out_img.get_qform(), affine, atol=1e-5)
    assert np.allclose(out_img.get_sform(), affine, atol=1e-5)

    out_path = tmp_path / "wrapped_phasediff.nii.gz"
    nib.save(out_img, out_path)

    # Background outside valid_mask must be exact zero.
    saved_data = nib.load(out_path).get_fdata()
    assert np.all(saved_data[~valid_mask] == 0.0)

    # Direct sdcflows.au2rads conversion (as run by fMRIPrep) must round-trip < 1e-3 rad.
    au_dir = tmp_path / "au"
    au_dir.mkdir()
    au_path = au2rads(str(out_path), newpath=str(au_dir))
    au_data = nib.load(au_path).get_fdata(dtype=np.float32)
    au_wrapped = np.angle(np.exp(1j * au_data)).astype(np.float32)
    err = np.abs(np.angle(np.exp(1j * (au_wrapped[valid_mask] - true_rad[valid_mask]))))
    assert np.max(err) < 1e-3


def test_arbitrary_units_phasediff_uses_au2rads_and_wraps_to_minus_pi_pi(tmp_path):
    raw = np.linspace(0, 4096, 16 * 16 * 8).round().astype(np.int16).reshape(16, 16, 8)
    raw[0, 0, 0] = 0
    raw[-1, -1, -1] = 4096
    in_path = tmp_path / "au_phasediff.nii.gz"
    nib.save(nib.Nifti1Image(raw, np.eye(4)), in_path)

    rad, src_img = phasediff_to_radians(in_path)
    assert src_img.shape == (16, 16, 8)
    assert rad.dtype == np.float32
    assert np.all(rad >= -np.pi) and np.all(rad < np.pi)
    expected = np.angle(np.exp(1j * (raw.astype(np.float64) / 4096.0 * 2.0 * np.pi)))
    assert np.max(np.abs(np.angle(np.exp(1j * (rad - expected))))) < 1e-4


def test_compute_foreground_mask_handles_rician_background_and_constant_block():
    rng = np.random.default_rng(7)
    zz, yy, xx = np.mgrid[0:20, 0:20, 0:12]
    r2 = ((zz - 10.0) / 6.0) ** 2 + ((yy - 10.0) / 6.0) ** 2 + ((xx - 6.0) / 4.0) ** 2
    brain = r2 <= 1.0
    mag = rng.uniform(1.0, 15.0, size=(20, 20, 12)).astype(np.float32)
    mag[brain] = 400.0 + rng.normal(0.0, 10.0, size=brain.sum()).astype(np.float32)
    # Add a single bright outlier voxel far from the brain to test largest CC filtering.
    mag[0, 0, 0] = 900.0

    mask = compute_foreground_mask(mag)
    assert mask.dtype == bool
    assert not mask[0, 0, 0]
    dice = 2.0 * np.logical_and(mask, brain).sum() / (mask.sum() + brain.sum())
    assert dice > 0.99

    const_block = np.zeros((16, 16, 8), dtype=np.float32)
    const_block[4:12, 4:12, 2:6] = 100.0
    const_mask = compute_foreground_mask(const_block)
    assert np.array_equal(const_mask, const_block > 0)

    empty_mask = compute_foreground_mask(np.zeros((8, 8, 8), dtype=np.float32))
    assert not empty_mask.any()


def test_normalize_magnitudes_equalizes_gain_and_preserves_echo_ratio():
    base = np.zeros((16, 16, 8), dtype=np.float32)
    base[4:12, 4:12, 2:6] = 100.0
    m1 = [base * 1.0, base * 3.0, base * 2.0]
    m2 = [base * 0.6, base * 1.8, base * 1.2]
    norm1, norm2, scales, group_med = normalize_magnitudes(m1, m2)
    assert np.isclose(group_med, 200.0, rtol=1e-2)
    assert np.allclose(scales, [2.0, 2.0 / 3.0, 1.0], rtol=1e-4)
    for n1, n2 in zip(norm1, norm2):
        assert np.isclose(np.median(n1[base > 0]), 200.0, rtol=1e-2)
        assert np.isclose(np.median(n2[base > 0]) / np.median(n1[base > 0]), 0.6, rtol=1e-3)


def test_normalize_magnitudes_clamps_negatives_and_handles_partial_mag2():
    base = np.zeros((16, 16, 8), dtype=np.float32)
    base[4:12, 4:12, 2:6] = 100.0
    m1_neg = base * 2.0
    m1_neg[0, 0, 0] = -25.0
    norm1, norm2, scales, group_med = normalize_magnitudes([base * 1.0, m1_neg], [base * 0.5, None])
    assert norm1[1][0, 0, 0] == 0.0
    assert norm2[0] is not None and norm2[1] is None
    assert np.isclose(group_med, 150.0, rtol=1e-2)
    assert len(scales) == 2

    with pytest.raises(ValueError):
        normalize_magnitudes([base], [base, base])


def test_non_unit_scaled_signed_int_falls_through_to_au2rads(tmp_path):
    raw = np.linspace(0, 4000, 16 * 16 * 8).round().astype(np.int16).reshape(16, 16, 8)
    raw[0, 0, 0] = 0
    raw[-1, -1, -1] = 4000
    img = nib.Nifti1Image(raw, np.eye(4))
    img.header.set_slope_inter(0.5, -1000.0)  # scaled range [-1000.0, +1000.0]
    in_path = tmp_path / "non_siemens_scaled.nii.gz"
    nib.save(img, in_path)

    rad, _ = phasediff_to_radians(in_path)
    au_dir = tmp_path / "au"
    au_dir.mkdir()
    au_data = nib.load(au2rads(str(in_path), newpath=str(au_dir))).get_fdata(dtype=np.float64)
    expected = np.angle(np.exp(1j * au_data)).astype(np.float32)
    assert np.max(np.abs(np.angle(np.exp(1j * (rad - expected))))) < 1e-5


def test_signed_12bit_2048_range_falls_through_to_au2rads(tmp_path):
    raw = np.linspace(-2048, 2047, 16 * 16 * 8).round().astype(np.int16).reshape(16, 16, 8)
    raw[0, 0, 0] = -2048
    raw[-1, -1, -1] = 2047
    in_path = tmp_path / "signed_2048.nii.gz"
    nib.save(nib.Nifti1Image(raw, np.eye(4)), in_path)

    rad, _ = phasediff_to_radians(in_path)
    au_dir = tmp_path / "au"
    au_dir.mkdir()
    au_data = nib.load(au2rads(str(in_path), newpath=str(au_dir))).get_fdata(dtype=np.float64)
    expected = np.angle(np.exp(1j * au_data)).astype(np.float32)
    assert np.max(np.abs(np.angle(np.exp(1j * (rad - expected))))) < 1e-5

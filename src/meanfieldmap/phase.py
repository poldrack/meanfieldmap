"""Phase conversion (au2rads), verified NIfTI encoding, and magnitude normalization."""

from __future__ import annotations

import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from sdcflows.utils.phasemanip import au2rads


def _wrap_to_minus_pi_pi(
    phase: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Wrap phase radians cleanly into the half-open interval [-pi, pi) as float32."""
    arr = np.asarray(phase, dtype=np.float64)
    finite = np.isfinite(arr)
    safe = np.where(finite, arr, 0.0)
    wrapped = np.angle(np.exp(1j * safe)).astype(np.float32)
    wrapped = np.where(wrapped >= np.float32(np.pi), np.float32(-np.pi), wrapped)
    keep = finite if valid_mask is None else (finite & np.asarray(valid_mask, dtype=bool))
    return np.where(keep, wrapped, np.float32(0.0)).astype(np.float32)


def _get_scaling_params(img: nib.Nifti1Image) -> tuple[float | None, float | None]:
    """Return effective (scl_slope, scl_inter) from dataobj or header."""
    slope = getattr(img.dataobj, "slope", None)
    inter = getattr(img.dataobj, "inter", None)
    if slope is None and inter is None:
        slope, inter = img.header.get_slope_inter()
    return (
        None if slope is None else float(slope),
        None if inter is None else float(inter),
    )


def phasediff_to_radians(path: Path) -> tuple[np.ndarray, nib.Nifti1Image]:
    """Load a BIDS phasediff NIfTI and convert phase values to float32 radians in [-pi, pi).

    Handles Siemens-scaled signed 12-bit NIfTIs (``scl_slope=2.0, scl_inter=-4096.0``)
    and existing radian float images directly without introducing a pi offset or partial-range
    min-max rescaling distortion, and delegates arbitrary-unit inputs to
    ``sdcflows.utils.phasemanip.au2rads``.
    """
    in_path = Path(path)
    src_img = nib.load(in_path)
    dtype = src_img.get_data_dtype()
    slope, inter = _get_scaling_params(src_img)
    fdata = np.asarray(src_img.get_fdata(dtype=np.float64))
    finite_mask = np.isfinite(fdata)
    finite_vals = fdata[finite_mask]

    if finite_vals.size == 0 or np.ptp(finite_vals) == 0.0:
        return np.zeros(fdata.shape, dtype=np.float32), src_img

    has_unit_scaling = (
        (slope is None or np.isclose(slope, 1.0, atol=1e-6))
        and (inter is None or np.isclose(inter, 0.0, atol=1e-6))
    )
    is_siemens_scaled = (
        np.issubdtype(dtype, np.integer)
        and slope is not None
        and inter is not None
        and np.isclose(slope, 2.0, atol=1e-6)
        and np.isclose(inter, -4096.0, atol=1e-3)
    )
    is_siemens_signed_12bit = (
        np.issubdtype(dtype, np.integer)
        and has_unit_scaling
        and finite_vals.min() < 0.0
        and finite_vals.min() >= -4096.5
        and finite_vals.max() <= 4096.5
        and max(abs(float(finite_vals.min())), abs(float(finite_vals.max()))) > 2048.5
    )
    is_float_radians = (
        np.issubdtype(dtype, np.floating)
        and has_unit_scaling
        and finite_vals.min() >= -np.pi - 1e-3
        and finite_vals.max() <= 2.0 * np.pi + 1e-3
    )

    if is_siemens_scaled or is_siemens_signed_12bit:
        # Siemens signed phase maps [-4096, +4096] directly to [-pi, +pi) without min-max stretch.
        rad_raw = fdata * (np.pi / 4096.0)
    elif is_float_radians:
        rad_raw = fdata
    else:
        with tempfile.TemporaryDirectory() as tmp_dir:
            rads_path = au2rads(str(in_path), newpath=tmp_dir)
            rad_raw = np.asarray(nib.load(rads_path).get_fdata(dtype=np.float64))

    return _wrap_to_minus_pi_pi(rad_raw, valid_mask=finite_mask), src_img


def radians_to_phasediff_image(
    radians: np.ndarray,
    affine: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> nib.Nifti1Image:
    """Encode wrapped phase radians into a BIDS-ready float32 NIfTI image in [0, 2*pi).

    Storing float32 radians in [0, 2*pi) with 0 outside ``valid_mask`` matches the native
    convention expected by ``sdcflows.utils.phasemanip.au2rads`` and FSL PRELUDE without
    12-bit quantization loss or pi-offset ambiguity.
    """
    arr = np.asarray(radians, dtype=np.float64)
    finite = np.isfinite(arr)
    wrapped = np.angle(np.exp(1j * np.where(finite, arr, 0.0)))
    encoded = np.mod(wrapped, 2.0 * np.pi).astype(np.float32)
    encoded = np.where(encoded >= np.float32(2.0 * np.pi), np.float32(0.0), encoded)

    if valid_mask is not None:
        mask = np.asarray(valid_mask, dtype=bool)
        if mask.shape != encoded.shape:
            raise ValueError(
                f"valid_mask shape {mask.shape} does not match radians shape {encoded.shape}"
            )
        encoded = np.where(mask, encoded, np.float32(0.0))

    encoded = np.where(finite, encoded, np.float32(0.0)).astype(np.float32)

    affine_arr = np.asarray(affine, dtype=np.float64)
    img = nib.Nifti1Image(encoded, affine_arr)
    img.set_data_dtype(np.float32)
    img.header.set_slope_inter(1.0, 0.0)
    img.header.set_xyzt_units("mm")
    img.set_qform(affine_arr, code=1)
    img.set_sform(affine_arr, code=1)
    return img


def _otsu_threshold_1d(values: np.ndarray, nbins: int = 256) -> float:
    """Compute 1D Otsu threshold on a non-empty 1D array of finite values."""
    hist, bin_edges = np.histogram(values, bins=nbins)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    weight1 = np.cumsum(hist).astype(np.float64)
    weight2 = np.cumsum(hist[::-1])[::-1].astype(np.float64)
    mean1 = np.cumsum(hist * bin_centers) / np.maximum(weight1, 1e-12)
    mean2 = (np.cumsum((hist * bin_centers)[::-1]) / np.maximum(weight2[::-1], 1e-12))[::-1]
    between_var = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    max_var = between_var.max()
    # Average all tied maximizing thresholds so the cut lands in the valley center, not the left edge.
    idx = float(np.mean(np.flatnonzero(np.isclose(between_var, max_var, rtol=1e-9, atol=0.0))))
    lo = int(np.floor(idx))
    hi = min(lo + 1, len(bin_centers) - 1)
    frac = idx - lo
    return float((1.0 - frac) * bin_centers[lo] + frac * bin_centers[hi])


def compute_foreground_mask(mag: np.ndarray) -> np.ndarray:
    """Compute a boolean foreground mask via 1D Otsu thresholding, largest CC, and 3D hole fill."""
    arr = np.asarray(mag, dtype=np.float64)
    valid = np.isfinite(arr) & (arr > 0.0)
    if not valid.any():
        return np.zeros(arr.shape, dtype=bool)

    pos = arr[valid]
    if np.isclose(pos.min(), pos.max(), rtol=0.0, atol=1e-12):
        bw = valid
    else:
        thresh = _otsu_threshold_1d(pos)
        bw = valid & (arr > thresh)
        if not bw.any():
            bw = valid

    labeled, num_features = ndimage.label(bw)
    if num_features > 1:
        sizes = np.bincount(labeled.ravel())[1:]
        bw = labeled == (int(np.argmax(sizes)) + 1)

    filled = ndimage.binary_fill_holes(bw)
    return np.asarray(filled, dtype=bool)


def _clamp_nonnegative(arr: np.ndarray) -> np.ndarray:
    """Clamp non-finite and negative intensities to 0.0 as float32."""
    a = np.asarray(arr, dtype=np.float32)
    return np.where(np.isfinite(a) & (a > 0.0), a, np.float32(0.0)).astype(np.float32)


def normalize_magnitudes(
    mag1_list: list[np.ndarray],
    mag2_list: list[np.ndarray | None] | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray | None], list[float], float]:
    """Normalize per-run magnitude intensities to a shared group foreground median.

    Each run's ``magnitude1`` (and ``magnitude2``, if present) is clamped to ``>= 0`` and scaled
    by ``group_median / m_k`` where ``m_k`` is the median foreground intensity of ``magnitude1_k``.
    Scaling ``magnitude2_k`` by the same factor preserves the relative echo-decay ratio.
    """
    if not mag1_list:
        raise ValueError("mag1_list must not be empty")

    if mag2_list is None:
        mag2_inputs: list[np.ndarray | None] = [None] * len(mag1_list)
    else:
        if len(mag2_list) != len(mag1_list):
            raise ValueError(
                f"mag2_list length ({len(mag2_list)}) does not match mag1_list length ({len(mag1_list)})"
            )
        mag2_inputs = list(mag2_list)

    clamped_mag1 = [_clamp_nonnegative(m) for m in mag1_list]
    run_medians: list[float] = []
    for idx, m1 in enumerate(clamped_mag1):
        mask = compute_foreground_mask(m1)
        if mask.any():
            med = float(np.median(m1[mask]))
        else:
            pos = m1[m1 > 0.0]
            if pos.size == 0:
                raise ValueError(f"Magnitude image at index {idx} has no positive foreground voxels")
            med = float(np.median(pos))
        if med <= 0.0:
            raise ValueError(f"Foreground median for magnitude image at index {idx} must be > 0, got {med}")
        run_medians.append(med)

    group_median = float(np.median(run_medians))
    scale_factors: list[float] = []
    norm_mag1: list[np.ndarray] = []
    norm_mag2: list[np.ndarray | None] = []

    for m1, m2, med in zip(clamped_mag1, mag2_inputs, run_medians):
        scale = group_median / med
        scale_factors.append(float(scale))
        norm_mag1.append((m1 * np.float32(scale)).astype(np.float32))
        if m2 is None:
            norm_mag2.append(None)
        else:
            norm_mag2.append((_clamp_nonnegative(m2) * np.float32(scale)).astype(np.float32))

    return norm_mag1, norm_mag2, scale_factors, group_median

"""Shared synthetic BIDS fixtures and helpers for meanfieldmap tests."""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np


def _write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


def _make_brain_magnitude_data(
    shape: tuple[int, int, int] = (24, 24, 16),
    shift_vox: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: float = 500.0,
) -> np.ndarray:
    """Create a 3D brain-like ellipsoid with internal structure for synthetic fieldmaps."""
    zz, yy, xx = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    cx = (shape[0] - 1) / 2.0 + shift_vox[0]
    cy = (shape[1] - 1) / 2.0 + shift_vox[1]
    cz = (shape[2] - 1) / 2.0 + shift_vox[2]

    r2 = ((zz - cx) / (shape[0] * 0.34)) ** 2 + ((yy - cy) / (shape[1] * 0.38)) ** 2 + ((xx - cz) / (shape[2] * 0.38)) ** 2
    mag = np.zeros(shape, dtype=np.float32)
    inside = r2 <= 1.0
    # Outer cortex brighter than inner core, plus an asymmetric landmark for rigid registration.
    mag[inside] = scale * (0.7 + 0.3 * np.sqrt(np.clip(r2[inside], 0.0, 1.0)))
    landmark = ((zz - (cx + 2.0)) ** 2 + (yy - (cy - 2.0)) ** 2 + (xx - cz) ** 2) <= 4.0
    mag[landmark & inside] *= 1.35
    return mag


def _save_siemens_phasediff(
    path: Path,
    phase_rad: np.ndarray,
    affine: np.ndarray,
) -> None:
    """Save a phase array in [-pi, pi) using Siemens int16 scaling (slope=2, inter=-4096)."""
    wrapped = np.angle(np.exp(1j * phase_rad))
    raw = np.round((wrapped / np.pi * 4096.0 + 4096.0) / 2.0)
    raw = np.clip(raw, 0, 4094).astype(np.int16)
    img = nib.Nifti1Image(raw, affine)
    img.header.set_slope_inter(2.0, -4096.0)
    img.set_qform(affine, code=1)
    img.set_sform(affine, code=1)
    nib.save(img, path)


def _save_float_nifti(path: Path, data: np.ndarray, affine: np.ndarray) -> None:
    img = nib.Nifti1Image(data.astype(np.float32), affine)
    img.set_qform(affine, code=1)
    img.set_sform(affine, code=1)
    nib.save(img, path)


def make_synthetic_bids(
    bids_dir: Path,
    *,
    subject: str = "01",
    n_sessions: int = 3,
    runs_per_session: int = 1,
    include_magnitude2: bool = True,
    include_unlinked_fmap: bool = False,
    include_existing_meanfmap: bool = False,
    include_sbref: bool = False,
    include_part_phase_bold: bool = False,
    include_pepolar_epi: bool = False,
    mismatched_delta_te_session: str | None = None,
    inject_phase_outlier_session: str | None = None,
    missing_magnitude1_session: str | None = None,
) -> Path:
    """Create a synthetic multi-session BIDS dataset with GRE phasediff fieldmaps and BOLDs."""
    bids_dir = Path(bids_dir)
    bids_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        bids_dir / "dataset_description.json",
        {
            "Name": "Synthetic Multi-Session Fieldmap Test Dataset",
            "BIDSVersion": "1.9.0",
            "DatasetType": "raw",
        },
    )

    shape = (24, 24, 16)
    affine = np.diag([2.0, 2.0, 3.0, 1.0])
    affine[:3, 3] = [-24.0, -24.0, -24.0]
    zz, yy, xx = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    base_phase = ((zz - 12.0) * 0.14 + (yy - 12.0) * 0.10 + (xx - 8.0) * 0.12).astype(np.float32)

    sub_prefix = f"sub-{subject}"
    rng = np.random.default_rng(12345)

    for ses_idx in range(1, n_sessions + 1):
        ses = f"{ses_idx:02d}"
        ses_dir = bids_dir / sub_prefix / f"ses-{ses}"
        fmap_dir = ses_dir / "fmap"
        func_dir = ses_dir / "func"
        fmap_dir.mkdir(parents=True, exist_ok=True)
        func_dir.mkdir(parents=True, exist_ok=True)

        # Create BOLD (+ optional sbref and part-phase) first so fmap IntendedFor can reference it.
        bold_rel = f"ses-{ses}/func/{sub_prefix}_ses-{ses}_task-rest_run-01_bold.nii.gz"
        bold_data = np.repeat(
            _make_brain_magnitude_data(shape, scale=300.0)[..., np.newaxis],
            2,
            axis=3,
        )
        _save_float_nifti(bids_dir / sub_prefix / bold_rel, bold_data, affine)
        _write_json(
            func_dir / f"{sub_prefix}_ses-{ses}_task-rest_run-01_bold.json",
            {
                "RepetitionTime": 1.6,
                "EchoTime": 0.022,
                "PhaseEncodingDirection": "j-",
                "TotalReadoutTime": 0.05,
                "TaskName": "rest",
            },
        )

        if include_sbref:
            _save_float_nifti(
                func_dir / f"{sub_prefix}_ses-{ses}_task-rest_run-01_sbref.nii.gz",
                _make_brain_magnitude_data(shape, scale=350.0),
                affine,
            )
            _write_json(
                func_dir / f"{sub_prefix}_ses-{ses}_task-rest_run-01_sbref.json",
                {
                    "RepetitionTime": 1.6,
                    "EchoTime": 0.022,
                    "PhaseEncodingDirection": "j-",
                    "TotalReadoutTime": 0.05,
                    "TaskName": "rest",
                },
            )

        if include_part_phase_bold:
            _save_float_nifti(
                func_dir / f"{sub_prefix}_ses-{ses}_task-rest_run-01_part-phase_bold.nii.gz",
                bold_data * 0.1,
                affine,
            )
            _write_json(
                func_dir / f"{sub_prefix}_ses-{ses}_task-rest_run-01_part-phase_bold.json",
                {
                    "RepetitionTime": 1.6,
                    "EchoTime": 0.022,
                    "PhaseEncodingDirection": "j-",
                    "TotalReadoutTime": 0.05,
                    "TaskName": "rest",
                },
            )

        if mismatched_delta_te_session == ses:
            te1, te2 = 0.00492, 0.00992
        else:
            te1, te2 = 0.00408, 0.00510

        for run_idx in range(1, runs_per_session + 1):
            run_str = f"{run_idx:02d}"
            stem = f"{sub_prefix}_ses-{ses}_run-{run_str}"
            shift = (0.2 * (ses_idx - 2), -0.15 * (run_idx - 1), 0.1 * (ses_idx - 2))
            mag1 = _make_brain_magnitude_data(shape, shift_vox=shift, scale=500.0 + 25.0 * ses_idx)

            if inject_phase_outlier_session == ses:
                phase = base_phase + rng.uniform(-np.pi, np.pi, size=shape).astype(np.float32)
            else:
                phase = base_phase + float(0.3 * ses_idx - 0.5)

            _save_siemens_phasediff(fmap_dir / f"{stem}_phasediff.nii.gz", phase, affine)
            _write_json(
                fmap_dir / f"{stem}_phasediff.json",
                {
                    "EchoTime1": te1,
                    "EchoTime2": te2,
                    "IntendedFor": [bold_rel],
                    "Manufacturer": "Siemens",
                    "MagneticFieldStrength": 7,
                    "PhaseEncodingDirection": "j-",
                },
            )

            if missing_magnitude1_session != ses:
                _save_float_nifti(fmap_dir / f"{stem}_magnitude1.nii.gz", mag1, affine)
                _write_json(
                    fmap_dir / f"{stem}_magnitude1.json",
                    {
                        "EchoTime": te1,
                        "Manufacturer": "Siemens",
                        "MagneticFieldStrength": 7,
                    },
                )

            if include_magnitude2:
                _save_float_nifti(fmap_dir / f"{stem}_magnitude2.nii.gz", mag1 * 0.75, affine)
                _write_json(
                    fmap_dir / f"{stem}_magnitude2.json",
                    {
                        "EchoTime": te2,
                        "Manufacturer": "Siemens",
                        "MagneticFieldStrength": 7,
                    },
                )

    if include_unlinked_fmap:
        fmap_dir = bids_dir / sub_prefix / "ses-01" / "fmap"
        stem = f"{sub_prefix}_ses-01_acq-unlinked"
        mag1 = _make_brain_magnitude_data(shape, scale=510.0)
        _save_siemens_phasediff(fmap_dir / f"{stem}_phasediff.nii.gz", base_phase + 0.25, affine)
        _write_json(
            fmap_dir / f"{stem}_phasediff.json",
            {
                "EchoTime1": 0.00408,
                "EchoTime2": 0.00510,
                "Manufacturer": "Siemens",
                "MagneticFieldStrength": 7,
                "PhaseEncodingDirection": "j-",
            },
        )
        _save_float_nifti(fmap_dir / f"{stem}_magnitude1.nii.gz", mag1, affine)
        _write_json(
            fmap_dir / f"{stem}_magnitude1.json",
            {"EchoTime": 0.00408, "Manufacturer": "Siemens", "MagneticFieldStrength": 7},
        )
        if include_magnitude2:
            _save_float_nifti(fmap_dir / f"{stem}_magnitude2.nii.gz", mag1 * 0.75, affine)
            _write_json(
                fmap_dir / f"{stem}_magnitude2.json",
                {"EchoTime": 0.00510, "Manufacturer": "Siemens", "MagneticFieldStrength": 7},
            )

    if include_pepolar_epi:
        fmap_dir = bids_dir / sub_prefix / "ses-01" / "fmap"
        _save_float_nifti(
            fmap_dir / f"{sub_prefix}_ses-01_dir-AP_epi.nii.gz",
            _make_brain_magnitude_data(shape, scale=400.0),
            affine,
        )
        _write_json(
            fmap_dir / f"{sub_prefix}_ses-01_dir-AP_epi.json",
            {"PhaseEncodingDirection": "j-", "TotalReadoutTime": 0.05},
        )

    if include_existing_meanfmap:
        mean_fmap_dir = bids_dir / sub_prefix / "ses-meanfmap" / "fmap"
        mean_func_dir = bids_dir / sub_prefix / "ses-meanfmap" / "func"
        mean_fmap_dir.mkdir(parents=True, exist_ok=True)
        mean_func_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{sub_prefix}_ses-meanfmap"
        mag1 = _make_brain_magnitude_data(shape, scale=500.0)
        _save_siemens_phasediff(mean_fmap_dir / f"{stem}_phasediff.nii.gz", base_phase, affine)
        _write_json(
            mean_fmap_dir / f"{stem}_phasediff.json",
            {"EchoTime1": 0.00408, "EchoTime2": 0.00510, "IntendedFor": []},
        )
        _save_float_nifti(mean_fmap_dir / f"{stem}_magnitude1.nii.gz", mag1, affine)
        _write_json(mean_fmap_dir / f"{stem}_magnitude1.json", {"EchoTime": 0.00408})
        _save_float_nifti(
            mean_func_dir / f"{stem}_task-rest_bold.nii.gz",
            _make_brain_magnitude_data(shape, scale=300.0)[..., np.newaxis],
            affine,
        )

    return bids_dir

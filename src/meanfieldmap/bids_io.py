"""BIDS session output writer, companion bids_filter.json, and sdcflows verification."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import shutil
import tempfile
from typing import Any

import nibabel as nib
import numpy as np
from sdcflows import fieldmaps as fm
from sdcflows.utils.wrangler import find_estimators

from meanfieldmap import __version__
from meanfieldmap.averaging import AveragingResult
from meanfieldmap.discovery import _create_subject_layout
from meanfieldmap.models import DiscoveryResult, FieldmapRun, normalize_entity_label
from meanfieldmap.phase import radians_to_phasediff_image

logger = logging.getLogger(__name__)

_SHARED_SCANNER_KEYS: tuple[str, ...] = (
    "Modality",
    "MagneticFieldStrength",
    "ImagingFrequency",
    "Manufacturer",
    "ManufacturersModelName",
    "ReceiveCoilName",
    "PhaseEncodingDirection",
    "MRAcquisitionType",
    "PulseSequenceDetails",
    "ScanningSequence",
    "SequenceVariant",
    "FlipAngle",
    "RepetitionTime",
    "PatientPosition",
)


def _values_agree(values: list[Any]) -> bool:
    """Return True when all metadata values match (preserving bool vs numeric distinction)."""
    first = values[0]
    first_is_bool = isinstance(first, bool)
    for val in values[1:]:
        if isinstance(val, bool) != first_is_bool:
            return False
        if val != first:
            return False
    return True


def _extract_shared_metadata(metadata_dicts: list[dict[str, Any]]) -> dict[str, Any]:
    """Extract standard BIDS scanner metadata keys whose values agree across all runs."""
    if not metadata_dicts:
        return {}
    shared: dict[str, Any] = {}
    for key in _SHARED_SCANNER_KEYS:
        if all(key in meta and meta[key] is not None for meta in metadata_dicts):
            vals = [meta[key] for meta in metadata_dicts]
            if _values_agree(vals):
                shared[key] = vals[0]
    return shared


def _save_float32_nifti(data: np.ndarray, affine: np.ndarray, out_path: Path) -> Path:
    """Save a 3D float32 NIfTI image with explicit qform and sform code=1."""
    aff = np.asarray(affine, dtype=np.float64)
    img = nib.Nifti1Image(np.asarray(data, dtype=np.float32), aff)
    img.set_data_dtype(np.float32)
    img.header.set_slope_inter(1.0, 0.0)
    img.header.set_xyzt_units("mm")
    img.set_qform(aff, code=1)
    img.set_sform(aff, code=1)
    nib.save(img, out_path)
    return out_path


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    """Write formatted UTF-8 JSON to disk."""
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def write_bids_session(
    output_dir: Path,
    subject: str,
    session_label: str,
    avg: AveragingResult,
    target_affine: np.ndarray,
    discovery: DiscoveryResult,
    overwrite: bool = False,
    inlier_runs: list[FieldmapRun] | None = None,
) -> dict[str, Path]:
    """Write averaged phasediff and magnitude volumes plus BIDS JSON sidecars to ``ses-<session_label>/fmap``."""
    out_root = Path(output_dir)
    norm_subject = normalize_entity_label(subject, "sub")
    norm_session = normalize_entity_label(session_label, "ses")

    sub_dir = out_root / f"sub-{norm_subject}"
    sessions_tsv = sub_dir / f"sub-{norm_subject}_sessions.tsv"
    if sessions_tsv.exists():
        logger.warning(
            "Existing %s detected; leaving sub-%s_sessions.tsv untouched.",
            sessions_tsv,
            norm_subject,
        )

    fmap_dir = sub_dir / f"ses-{norm_session}" / "fmap"
    if fmap_dir.exists() or fmap_dir.is_symlink():
        if not overwrite:
            raise FileExistsError(
                f"Target fieldmap directory already exists: {fmap_dir}. Pass overwrite=True to replace it."
            )
        if fmap_dir.is_symlink():
            fmap_dir.unlink()
        else:
            shutil.rmtree(fmap_dir)
    fmap_dir.mkdir(parents=True, exist_ok=True)

    runs_for_meta = list(discovery.runs) if inlier_runs is None else list(inlier_runs)
    stem = f"sub-{norm_subject}_ses-{norm_session}"

    pd_nii_path = fmap_dir / f"{stem}_phasediff.nii.gz"
    pd_img = radians_to_phasediff_image(avg.mean_phase_rad, target_affine, avg.valid_mask)
    nib.save(pd_img, pd_nii_path)

    pd_meta = _extract_shared_metadata([r.metadata for r in runs_for_meta])
    pd_meta["EchoTime1"] = float(discovery.echo_time1)
    pd_meta["EchoTime2"] = float(discovery.echo_time2)
    pd_meta["IntendedFor"] = list(discovery.intended_for)
    pd_json_path = _write_json(fmap_dir / f"{stem}_phasediff.json", pd_meta)

    mag1_nii_path = _save_float32_nifti(
        avg.mean_mag1, target_affine, fmap_dir / f"{stem}_magnitude1.nii.gz"
    )
    mag1_meta = _extract_shared_metadata([r.mag1_metadata for r in runs_for_meta])
    mag1_meta["EchoTime"] = float(discovery.echo_time1)
    mag1_json_path = _write_json(fmap_dir / f"{stem}_magnitude1.json", mag1_meta)

    written: dict[str, Path] = {
        "phasediff": pd_nii_path,
        "phasediff_json": pd_json_path,
        "magnitude1": mag1_nii_path,
        "magnitude1_json": mag1_json_path,
    }

    if avg.mean_mag2 is not None:
        mag2_nii_path = _save_float32_nifti(
            avg.mean_mag2, target_affine, fmap_dir / f"{stem}_magnitude2.nii.gz"
        )
        mag2_dicts = [r.mag2_metadata for r in runs_for_meta if r.mag2_metadata is not None]
        mag2_meta = (
            _extract_shared_metadata(mag2_dicts)
            if mag2_dicts and len(mag2_dicts) == len(runs_for_meta)
            else {}
        )
        mag2_meta["EchoTime"] = float(discovery.echo_time2)
        mag2_json_path = _write_json(fmap_dir / f"{stem}_magnitude2.json", mag2_meta)
        written["magnitude2"] = mag2_nii_path
        written["magnitude2_json"] = mag2_json_path

    return written


def write_bids_filter(qc_dir: Path, subject: str, session_label: str) -> Path:
    """Write an fMRIPrep-compatible ``bids_filter.json`` selecting the averaged fieldmap session."""
    norm_subject = normalize_entity_label(subject, "sub")
    norm_session = normalize_entity_label(session_label, "ses")
    qc_root = Path(qc_dir)
    qc_root.mkdir(parents=True, exist_ok=True)
    filter_path = qc_root / f"sub-{norm_subject}_ses-{norm_session}_bids_filter.json"
    return _write_json(
        filter_path,
        {"fmap": {"datatype": "fmap", "session": norm_session}},
    )


def write_derivatives_description(derivatives_root: Path) -> Path:
    """Write a BIDS-derivative ``dataset_description.json`` at ``derivatives_root``."""
    deriv_root = Path(derivatives_root)
    deriv_root.mkdir(parents=True, exist_ok=True)
    desc_path = deriv_root / "dataset_description.json"
    return _write_json(
        desc_path,
        {
            "Name": "meanfieldmap derivatives",
            "BIDSVersion": "1.9.0",
            "DatasetType": "derivative",
            "GeneratedBy": [
                {
                    "Name": "meanfieldmap",
                    "Version": __version__,
                }
            ],
        },
    )


def verify_with_sdcflows(
    bids_dir: Path,
    output_dir: Path,
    subject: str,
    session_label: str,
    bids_filter_path: Path,
    expected_intended_for: list[str],
) -> bool:
    """Verify the written fieldmap session is discovered cleanly as one PHASEDIFF estimator by sdcflows."""
    bids_root = Path(bids_dir).resolve()
    out_root = Path(output_dir).resolve()
    norm_subject = normalize_entity_label(subject, "sub")
    norm_session = normalize_entity_label(session_label, "ses")

    filter_file = Path(bids_filter_path)
    filter_payload = json.loads(filter_file.read_text(encoding="utf-8"))
    if isinstance(filter_payload, dict) and isinstance(filter_payload.get("fmap"), dict):
        fmap_filters = dict(filter_payload["fmap"])
    elif isinstance(filter_payload, dict):
        fmap_filters = dict(filter_payload)
    else:
        raise RuntimeError(f"Invalid bids_filter.json structure in {filter_file}")

    target_ses_dir = (out_root / f"sub-{norm_subject}" / f"ses-{norm_session}").resolve()
    if not target_ses_dir.is_dir():
        raise RuntimeError(
            f"Averaged session directory not found for sdcflows verification: {target_ses_dir}"
        )

    def _verify_layout(layout_root: Path) -> bool:
        try:
            layout = _create_subject_layout(layout_root, norm_subject)
        except ValueError as err:
            raise RuntimeError(str(err)) from err
        fm.clear_registry()
        estimators = find_estimators(
            layout=layout,
            subject=norm_subject,
            bids_filters=fmap_filters,
            fmapless=False,
        )
        if len(estimators) != 1:
            raise RuntimeError(
                f"Expected exactly 1 sdcflows estimator for sub-{norm_subject} ses-{norm_session}, "
                f"found {len(estimators)}: {estimators!r}"
            )
        est = estimators[0]
        if est.method != fm.EstimatorType.PHASEDIFF:
            raise RuntimeError(
                f"Expected sdcflows estimator of type PHASEDIFF, got {est.method!r}"
            )

        expected_sub_part = f"sub-{norm_subject}"
        expected_ses_part = f"ses-{norm_session}"
        for src in est.sources:
            parts = Path(src.path).parts
            if expected_sub_part not in parts or expected_ses_part not in parts:
                raise RuntimeError(
                    f"Estimator source {src.path} does not belong to {expected_sub_part}/{expected_ses_part}"
                )

        if expected_intended_for:
            missing_targets = [
                target
                for target in expected_intended_for
                if est.bids_id not in fm._intents.get(target, set())
            ]
            if missing_targets:
                raise RuntimeError(
                    f"Estimator {est.bids_id!r} IntendedFor mapping did not cover expected targets: {missing_targets}"
                )

        return True

    if out_root == bids_root:
        return _verify_layout(bids_root)

    with tempfile.TemporaryDirectory(prefix="meanfieldmap_sdcflows_") as tmp_dir:
        overlay_root = Path(tmp_dir)
        bids_desc = bids_root / "dataset_description.json"
        if bids_desc.exists():
            (overlay_root / "dataset_description.json").symlink_to(bids_desc.resolve())

        overlay_sub = overlay_root / f"sub-{norm_subject}"
        overlay_sub.mkdir(parents=True, exist_ok=True)
        orig_sub = bids_root / f"sub-{norm_subject}"
        if orig_sub.is_dir():
            for ses_entry in sorted(orig_sub.glob("ses-*")):
                if ses_entry.is_dir() and ses_entry.name != f"ses-{norm_session}":
                    (overlay_sub / ses_entry.name).symlink_to(ses_entry.resolve())

        (overlay_sub / f"ses-{norm_session}").symlink_to(target_ses_dir)
        return _verify_layout(overlay_root)

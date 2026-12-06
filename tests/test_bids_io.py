"""Tests for BIDS session writer, bids_filter.json, derivatives metadata, and sdcflows verification."""

from __future__ import annotations

from dataclasses import replace
import json
import logging
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from meanfieldmap import __version__
from meanfieldmap.averaging import AveragingResult
from meanfieldmap.bids_io import (
    verify_with_sdcflows,
    write_bids_filter,
    write_bids_session,
    write_derivatives_description,
)
from meanfieldmap.discovery import discover_subject_data
from conftest import make_synthetic_bids


def _make_avg_result(
    shape: tuple[int, int, int] = (24, 24, 16),
    *,
    include_mag2: bool = True,
) -> AveragingResult:
    zz, yy, xx = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    valid_mask = (
        ((zz - 11.5) / 8.0) ** 2 + ((yy - 11.5) / 9.0) ** 2 + ((xx - 7.5) / 6.0) ** 2
    ) <= 1.0
    phase = np.where(
        valid_mask,
        ((zz - 11.5) * 0.14 + (yy - 11.5) * 0.10 + (xx - 7.5) * 0.12),
        0.0,
    ).astype(np.float32)
    phase = np.angle(np.exp(1j * phase)).astype(np.float32)
    mag1 = np.where(valid_mask, 500.0, 0.0).astype(np.float32)
    mag2 = np.where(valid_mask, 375.0, 0.0).astype(np.float32) if include_mag2 else None
    cov = np.where(valid_mask, 3.0, 0.0).astype(np.float32)
    return AveragingResult(
        mean_mag1=mag1,
        mean_mag2=mag2,
        mean_phase_rad=phase,
        coverage_weight=cov,
        valid_mask=valid_mask,
    )


def _target_affine() -> np.ndarray:
    aff = np.diag([1.0, 1.0, 1.0, 1.0])
    aff[:3, 3] = [-12.0, -12.0, -8.0]
    return aff


def test_write_bids_session_and_sdcflows_verification_sparse_overlay(tmp_path: Path) -> None:
    bids_dir = make_synthetic_bids(tmp_path / "bids")
    discovery = discover_subject_data(bids_dir, "01")
    avg = _make_avg_result(include_mag2=True)
    affine = _target_affine()

    ses1_json_before = (
        bids_dir / "sub-01" / "ses-01" / "fmap" / "sub-01_ses-01_run-01_phasediff.json"
    ).read_text()

    out_dir = tmp_path / "out_overlay"
    written = write_bids_session(out_dir, "01", "meanfmap", avg, affine, discovery, overwrite=False)

    assert not (out_dir / "dataset_description.json").exists()
    ses_dir = out_dir / "sub-01" / "ses-meanfmap"
    fmap_dir = ses_dir / "fmap"
    assert (fmap_dir / "sub-01_ses-meanfmap_phasediff.nii.gz").exists()
    assert (fmap_dir / "sub-01_ses-meanfmap_magnitude1.nii.gz").exists()
    assert (fmap_dir / "sub-01_ses-meanfmap_magnitude2.nii.gz").exists()

    expected_names = {
        "sub-01_ses-meanfmap_phasediff.nii.gz",
        "sub-01_ses-meanfmap_phasediff.json",
        "sub-01_ses-meanfmap_magnitude1.nii.gz",
        "sub-01_ses-meanfmap_magnitude1.json",
        "sub-01_ses-meanfmap_magnitude2.nii.gz",
        "sub-01_ses-meanfmap_magnitude2.json",
    }
    assert {p.name for p in fmap_dir.iterdir()} == expected_names
    assert [p.name for p in ses_dir.iterdir()] == ["fmap"]

    pd_img = nib.load(written["phasediff"])
    assert pd_img.get_data_dtype() == np.float32
    assert pd_img.get_qform(coded=True)[1] == 1
    assert pd_img.get_sform(coded=True)[1] == 1
    np.testing.assert_allclose(pd_img.affine, affine, atol=1e-6)
    pd_data = np.asarray(pd_img.dataobj)
    assert float(pd_data.min()) >= 0.0
    assert float(pd_data.max()) < 2.0 * np.pi

    mag1_img = nib.load(written["magnitude1"])
    assert mag1_img.get_data_dtype() == np.float32
    np.testing.assert_allclose(mag1_img.affine, affine, atol=1e-6)

    pd_meta = json.loads(written["phasediff_json"].read_text())
    assert pd_meta["EchoTime1"] == discovery.echo_time1
    assert pd_meta["EchoTime2"] == discovery.echo_time2
    assert pd_meta["IntendedFor"] == discovery.intended_for
    assert pd_meta["Manufacturer"] == "Siemens"
    assert pd_meta["MagneticFieldStrength"] == 7
    assert pd_meta["PhaseEncodingDirection"] == "j-"

    mag1_meta = json.loads(written["magnitude1_json"].read_text())
    assert mag1_meta["EchoTime"] == discovery.echo_time1
    assert mag1_meta["Manufacturer"] == "Siemens"
    mag2_meta = json.loads(written["magnitude2_json"].read_text())
    assert mag2_meta["EchoTime"] == discovery.echo_time2
    assert mag2_meta["Manufacturer"] == "Siemens"

    qc_dir = out_dir / "derivatives" / "meanfieldmap" / "sub-01"
    filter_path = write_bids_filter(qc_dir, "01", "meanfmap")
    assert filter_path.parent == qc_dir
    assert json.loads(filter_path.read_text()) == {"fmap": {"datatype": "fmap", "session": "meanfmap"}}

    assert verify_with_sdcflows(bids_dir, out_dir, "01", "meanfmap", filter_path, discovery.intended_for) is True
    assert (
        bids_dir / "sub-01" / "ses-01" / "fmap" / "sub-01_ses-01_run-01_phasediff.json"
    ).read_text() == ses1_json_before


def test_overwrite_guard_and_clean_replacement_and_sessions_tsv_untouched(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    bids_dir = make_synthetic_bids(tmp_path / "bids")
    discovery = discover_subject_data(bids_dir, "01")
    affine = _target_affine()
    avg_with_mag2 = _make_avg_result(include_mag2=True)
    avg_without_mag2 = _make_avg_result(include_mag2=False)

    sessions_tsv = bids_dir / "sub-01" / "sub-01_sessions.tsv"
    original_tsv = "session_id\nses-01\nses-02\n"
    sessions_tsv.write_text(original_tsv)

    with caplog.at_level(logging.WARNING):
        write_bids_session(bids_dir, "01", "meanfmap", avg_with_mag2, affine, discovery, overwrite=False)

    assert sessions_tsv.read_text() == original_tsv
    assert "sessions.tsv" in caplog.text

    qc_dir = bids_dir / "derivatives" / "meanfieldmap" / "sub-01"
    filter_path = write_bids_filter(qc_dir, "01", "meanfmap")
    assert verify_with_sdcflows(bids_dir, bids_dir, "01", "meanfmap", filter_path, discovery.intended_for) is True

    with pytest.raises(FileExistsError):
        write_bids_session(bids_dir, "01", "meanfmap", avg_without_mag2, affine, discovery, overwrite=False)

    written = write_bids_session(
        bids_dir, "01", "meanfmap", avg_without_mag2, affine, discovery, overwrite=True
    )
    assert "magnitude2" not in written
    assert "magnitude2_json" not in written
    assert not (bids_dir / "sub-01" / "ses-meanfmap" / "fmap" / "sub-01_ses-meanfmap_magnitude2.nii.gz").exists()
    assert not (bids_dir / "sub-01" / "ses-meanfmap" / "fmap" / "sub-01_ses-meanfmap_magnitude2.json").exists()
    assert sessions_tsv.read_text() == original_tsv
    assert verify_with_sdcflows(bids_dir, bids_dir, "01", "meanfmap", filter_path, discovery.intended_for) is True


def test_shared_metadata_agreement_and_inlier_runs_override_and_entity_normalization(tmp_path: Path) -> None:
    bids_dir = make_synthetic_bids(tmp_path / "bids")
    discovery = discover_subject_data(bids_dir, "01")
    r1, r2, r3 = discovery.runs

    inlier1 = replace(
        r1,
        metadata={**r1.metadata, "ReceiveCoilName": "Nova32ch", "PulseSequenceDetails": "seq_a"},
        mag1_metadata={**r1.mag1_metadata, "ReceiveCoilName": "Nova32ch", "FlipAngle": 60},
    )
    inlier2 = replace(
        r2,
        metadata={**r2.metadata, "ReceiveCoilName": "Nova32ch", "PulseSequenceDetails": "seq_b"},
        mag1_metadata={**r2.mag1_metadata, "ReceiveCoilName": "Nova32ch", "FlipAngle": 60.0},
    )
    outlier3 = replace(
        r3,
        metadata={**r3.metadata, "ReceiveCoilName": "HeadNeck20", "Manufacturer": "GE"},
        mag1_metadata={**r3.mag1_metadata, "ReceiveCoilName": "HeadNeck20"},
    )
    modified_discovery = replace(discovery, runs=[inlier1, inlier2, outlier3])

    out_dir = tmp_path / "out"
    avg = _make_avg_result(include_mag2=True)
    written = write_bids_session(
        out_dir,
        "sub-01",
        "ses-meanfmap",
        avg,
        _target_affine(),
        modified_discovery,
        overwrite=False,
        inlier_runs=[inlier1, inlier2],
    )

    pd_meta = json.loads(written["phasediff_json"].read_text())
    assert pd_meta["ReceiveCoilName"] == "Nova32ch"
    assert pd_meta["Manufacturer"] == "Siemens"
    assert "PulseSequenceDetails" not in pd_meta

    mag1_meta = json.loads(written["magnitude1_json"].read_text())
    assert mag1_meta["ReceiveCoilName"] == "Nova32ch"
    assert mag1_meta["FlipAngle"] == 60

    filter_path = write_bids_filter(out_dir / "qc", "sub-01", "ses-meanfmap")
    assert filter_path.name == "sub-01_ses-meanfmap_bids_filter.json"
    assert verify_with_sdcflows(
        bids_dir, out_dir, "sub-01", "ses-meanfmap", filter_path, discovery.intended_for
    ) is True


def test_write_derivatives_description(tmp_path: Path) -> None:
    deriv_root = tmp_path / "derivatives" / "meanfieldmap"
    desc_path = write_derivatives_description(deriv_root)
    assert desc_path == deriv_root / "dataset_description.json"
    payload = json.loads(desc_path.read_text())
    assert payload["Name"]
    assert payload["BIDSVersion"] == "1.9.0"
    assert payload["DatasetType"] == "derivative"
    assert payload["GeneratedBy"] == [{"Name": "meanfieldmap", "Version": __version__}]


def test_verify_with_sdcflows_raises_on_mismatches(tmp_path: Path) -> None:
    bids_dir = make_synthetic_bids(tmp_path / "bids")
    discovery = discover_subject_data(bids_dir, "01")
    out_dir = tmp_path / "out"
    write_bids_session(out_dir, "01", "meanfmap", _make_avg_result(), _target_affine(), discovery)

    qc_dir = out_dir / "qc"
    filter_path = write_bids_filter(qc_dir, "01", "meanfmap")

    # Missing IntendedFor target
    with pytest.raises(RuntimeError, match="IntendedFor"):
        verify_with_sdcflows(
            bids_dir,
            out_dir,
            "01",
            "meanfmap",
            filter_path,
            [*discovery.intended_for, "ses-99/func/sub-01_ses-99_task-rest_bold.nii.gz"],
        )

    # Filter pointing to non-existent session -> 0 estimators found
    bad_filter = qc_dir / "bad_filter.json"
    bad_filter.write_text(json.dumps({"fmap": {"datatype": "fmap", "session": "doesnotexist"}}))
    with pytest.raises(RuntimeError, match="estimator"):
        verify_with_sdcflows(bids_dir, out_dir, "01", "meanfmap", bad_filter, discovery.intended_for)

    # Extra phasediff run in ses-meanfmap -> >1 estimator returned
    fmap_dir = out_dir / "sub-01" / "ses-meanfmap" / "fmap"
    for suffix in ("phasediff.nii.gz", "phasediff.json", "magnitude1.nii.gz", "magnitude1.json"):
        src = fmap_dir / f"sub-01_ses-meanfmap_{suffix}"
        dst = fmap_dir / f"sub-01_ses-meanfmap_run-02_{suffix}"
        dst.write_bytes(src.read_bytes())
    with pytest.raises(RuntimeError, match="Expected exactly 1"):
        verify_with_sdcflows(bids_dir, out_dir, "01", "meanfmap", filter_path, discovery.intended_for)


def test_verify_with_sdcflows_relative_paths_sparse_overlay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bids_dir = make_synthetic_bids(tmp_path / "bids")
    discovery = discover_subject_data(bids_dir, "01")
    out_dir = tmp_path / "out_overlay"
    write_bids_session(out_dir, "01", "meanfmap", _make_avg_result(), _target_affine(), discovery)
    filter_path = write_bids_filter(out_dir / "qc", "01", "meanfmap")

    monkeypatch.chdir(tmp_path)
    assert (
        verify_with_sdcflows(
            Path("./bids"),
            Path("./out_overlay"),
            "01",
            "meanfmap",
            Path("./out_overlay/qc/sub-01_ses-meanfmap_bids_filter.json"),
            discovery.intended_for,
        )
        is True
    )


def test_verify_with_sdcflows_ignores_sibling_subjects_when_in_place(tmp_path: Path) -> None:
    bids_dir = make_synthetic_bids(tmp_path / "bids")
    discovery = discover_subject_data(bids_dir, "01")

    # Add an unrelated sibling subject with malformed JSON metadata; unscoped indexing would fail.
    bad_sub_fmap = bids_dir / "sub-02" / "ses-01" / "fmap"
    bad_sub_fmap.mkdir(parents=True, exist_ok=True)
    (bad_sub_fmap / "sub-02_ses-01_phasediff.nii.gz").write_bytes(b"")
    (bad_sub_fmap / "sub-02_ses-01_phasediff.json").write_text("{not valid json", encoding="utf-8")

    write_bids_session(bids_dir, "01", "meanfmap", _make_avg_result(), _target_affine(), discovery)
    filter_path = write_bids_filter(
        bids_dir / "derivatives" / "meanfieldmap" / "sub-01", "01", "meanfmap"
    )
    assert (
        verify_with_sdcflows(
            bids_dir, bids_dir, "01", "meanfmap", filter_path, discovery.intended_for
        )
        is True
    )

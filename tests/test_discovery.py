"""Tests for data models and BIDS phasediff discovery."""

from __future__ import annotations

import json
import logging

import pytest

from conftest import make_synthetic_bids
from meanfieldmap.discovery import discover_subject_data, normalize_entity_label
from meanfieldmap.models import PipelineConfig


def test_normalize_entity_label_strips_prefix_without_double_prefix():
    assert normalize_entity_label("sub-07", "sub") == "07"
    assert normalize_entity_label("07", "sub") == "07"
    assert normalize_entity_label("ses-meanfmap", "ses") == "meanfmap"
    assert normalize_entity_label("meanfmap", "ses") == "meanfmap"
    with pytest.raises(ValueError):
        normalize_entity_label("sub-", "sub")


def test_pipeline_config_normalizes_labels_and_sets_spec_defaults(tmp_path):
    cfg = PipelineConfig(
        bids_dir=tmp_path,
        participant_label="sub-07",
        session_label="ses-meanfmap",
        sessions=["ses-01", "02"],
    )
    assert cfg.participant_label == "07"
    assert cfg.session_label == "meanfmap"
    assert cfg.output_dir == tmp_path
    assert cfg.qc_dir is None
    assert cfg.voxel_size == 1.0
    assert cfg.reference is None
    assert cfg.sessions == ["01", "02"]
    assert cfg.exclude is None
    assert cfg.phase_z_thresh == 3.5
    assert cfg.mag_z_thresh == 3.5
    assert cfg.min_mag_corr == 0.70
    assert cfg.min_fov_overlap == 0.80
    assert cfg.min_coverage_fraction == 0.0
    assert cfg.no_outlier_filter is False
    assert cfg.threads is None
    assert cfg.overwrite is False
    assert cfg.dry_run is False


def test_pipeline_config_preserves_explicit_paths_and_validates_bounds(tmp_path):
    out_dir = tmp_path / "out"
    qc_dir = tmp_path / "qc"
    ref_path = tmp_path / "ref.nii.gz"
    cfg = PipelineConfig(
        bids_dir=tmp_path,
        participant_label="01",
        output_dir=out_dir,
        qc_dir=qc_dir,
        voxel_size=None,
        reference=ref_path,
        min_coverage_fraction=0.5,
    )
    assert cfg.output_dir == out_dir
    assert cfg.qc_dir == qc_dir
    assert cfg.reference == ref_path
    assert cfg.voxel_size is None

    with pytest.raises(ValueError, match="voxel_size"):
        PipelineConfig(bids_dir=tmp_path, participant_label="01", voxel_size=0.0)
    with pytest.raises(ValueError, match="voxel_size"):
        PipelineConfig(bids_dir=tmp_path, participant_label="01", voxel_size=float("nan"))
    with pytest.raises(ValueError, match="voxel_size"):
        PipelineConfig(bids_dir=tmp_path, participant_label="01", voxel_size=float("inf"))
    with pytest.raises(ValueError, match="phase_z_thresh"):
        PipelineConfig(bids_dir=tmp_path, participant_label="01", phase_z_thresh=-1.0)
    with pytest.raises(ValueError, match="phase_z_thresh"):
        PipelineConfig(bids_dir=tmp_path, participant_label="01", phase_z_thresh=float("nan"))
    with pytest.raises(ValueError, match="mag_z_thresh"):
        PipelineConfig(bids_dir=tmp_path, participant_label="01", mag_z_thresh=0.0)
    with pytest.raises(ValueError, match="mag_z_thresh"):
        PipelineConfig(bids_dir=tmp_path, participant_label="01", mag_z_thresh=float("inf"))
    with pytest.raises(ValueError, match="min_mag_corr"):
        PipelineConfig(bids_dir=tmp_path, participant_label="01", min_mag_corr=1.1)
    with pytest.raises(ValueError, match="min_mag_corr"):
        PipelineConfig(bids_dir=tmp_path, participant_label="01", min_mag_corr=float("nan"))
    with pytest.raises(ValueError, match="min_fov_overlap"):
        PipelineConfig(bids_dir=tmp_path, participant_label="01", min_fov_overlap=-0.1)
    with pytest.raises(ValueError, match="min_fov_overlap"):
        PipelineConfig(bids_dir=tmp_path, participant_label="01", min_fov_overlap=float("nan"))
    with pytest.raises(ValueError, match="min_coverage_fraction"):
        PipelineConfig(bids_dir=tmp_path, participant_label="01", min_coverage_fraction=1.5)
    with pytest.raises(ValueError, match="min_coverage_fraction"):
        PipelineConfig(bids_dir=tmp_path, participant_label="01", min_coverage_fraction=float("nan"))
    with pytest.raises(ValueError, match="min_inliers"):
        PipelineConfig(bids_dir=tmp_path, participant_label="01", min_inliers=0)
    with pytest.raises(ValueError, match="threads"):
        PipelineConfig(bids_dir=tmp_path, participant_label="01", threads=0)


def test_discovers_all_phasediff_including_unlinked_and_excludes_target_session(tmp_path):
    bids_dir = make_synthetic_bids(
        tmp_path,
        include_unlinked_fmap=True,
        include_existing_meanfmap=True,
    )
    res = discover_subject_data(
        bids_dir,
        participant_label="sub-01",
        session_label="ses-meanfmap",
    )
    assert res.subject == "01"
    assert all(r.session != "meanfmap" for r in res.runs)
    assert any(r.run_id.endswith("unlinked") or "IntendedFor" not in r.metadata for r in res.runs)
    assert len(res.runs) == 4  # 3 linked + 1 unlinked, excluding ses-meanfmap
    assert all("meanfmap" not in target for target in res.intended_for)


def test_intended_for_includes_only_magnitude_bold_not_sbref_or_part_phase(tmp_path):
    bids_dir = make_synthetic_bids(
        tmp_path,
        include_sbref=True,
        include_part_phase_bold=True,
    )
    res = discover_subject_data(bids_dir, participant_label="01")
    assert res.intended_for == [
        "ses-01/func/sub-01_ses-01_task-rest_run-01_bold.nii.gz",
        "ses-02/func/sub-01_ses-02_task-rest_run-01_bold.nii.gz",
        "ses-03/func/sub-01_ses-03_task-rest_run-01_bold.nii.gz",
    ]


def test_mixed_delta_te_raises_informative_error(tmp_path):
    bids_dir = make_synthetic_bids(tmp_path, mismatched_delta_te_session="02")
    with pytest.raises(ValueError, match=r"Delta TE|delta_te|EchoTime"):
        discover_subject_data(bids_dir, participant_label="01")


def test_sessions_and_exclude_filters_and_non_phasediff_warning(tmp_path, caplog):
    bids_dir = make_synthetic_bids(
        tmp_path,
        runs_per_session=2,
        include_pepolar_epi=True,
    )
    with caplog.at_level(logging.WARNING):
        res = discover_subject_data(
            bids_dir,
            participant_label="01",
            sessions=["01", "02"],
            exclude=["ses-02_run-01"],
        )
    assert [r.run_id for r in res.runs] == [
        "ses-01_run-01",
        "ses-01_run-02",
        "ses-02_run-02",
    ]
    assert len(res.excluded_runs) == 1
    assert res.excluded_runs[0][0].run_id == "ses-02_run-01"
    assert res.excluded_runs[0][1] == "manual_exclude"
    assert len(res.skipped_non_phasediff) == 1
    assert res.skipped_non_phasediff[0].name == "sub-01_ses-01_dir-AP_epi.nii.gz"
    assert "non-phasediff" in caplog.text.lower() or "skipping" in caplog.text.lower()


def test_skips_phasediff_missing_magnitude1_or_echo_times_with_warning(tmp_path, caplog):
    bids_dir_4 = make_synthetic_bids(tmp_path, n_sessions=4, missing_magnitude1_session="02")
    pd_json = bids_dir_4 / "sub-01" / "ses-03" / "fmap" / "sub-01_ses-03_run-01_phasediff.json"
    meta = json.loads(pd_json.read_text())
    del meta["EchoTime2"]
    pd_json.write_text(json.dumps(meta))

    with caplog.at_level(logging.WARNING):
        res = discover_subject_data(bids_dir_4, participant_label="01")
    assert [r.session for r in res.runs] == ["01", "04"]
    assert "magnitude1" in caplog.text.lower()
    assert "echotime" in caplog.text.lower()


def test_raises_when_fewer_than_min_runs_remain(tmp_path):
    bids_dir = make_synthetic_bids(tmp_path, n_sessions=2)
    with pytest.raises(ValueError, match=r"at least 2"):
        discover_subject_data(
            bids_dir,
            participant_label="01",
            exclude=["ses-02_run-01"],
        )


def test_allows_shifted_echo_times_with_matching_delta_te(tmp_path):
    bids_dir = make_synthetic_bids(tmp_path, n_sessions=2)
    pd_json = bids_dir / "sub-01" / "ses-02" / "fmap" / "sub-01_ses-02_run-01_phasediff.json"
    meta = json.loads(pd_json.read_text())
    # Shift both EchoTime1 and EchoTime2 by +0.001 s, preserving delta_te = 0.00102 s.
    meta["EchoTime1"] = 0.00508
    meta["EchoTime2"] = 0.00610
    pd_json.write_text(json.dumps(meta))

    res = discover_subject_data(bids_dir, participant_label="01")
    assert len(res.runs) == 2
    assert res.delta_te == pytest.approx(0.00102, abs=1e-6)


def test_discovery_errors_and_exclude_edge_cases(tmp_path, caplog):
    with pytest.raises(FileNotFoundError):
        discover_subject_data(tmp_path / "missing_bids", participant_label="01")

    bids_dir = make_synthetic_bids(tmp_path, n_sessions=2)
    with pytest.raises(ValueError, match="sub-99"):
        discover_subject_data(bids_dir, participant_label="99")

    with pytest.raises(ValueError, match="exclude"):
        discover_subject_data(bids_dir, participant_label="01", exclude=[""])

    with caplog.at_level(logging.WARNING):
        res = discover_subject_data(bids_dir, participant_label="01", exclude=["does-not-match"])
    assert len(res.runs) == 2
    assert "matched no" in caplog.text.lower()


def test_skips_phasediff_with_null_non_numeric_or_nan_echo_times(tmp_path, caplog):
    bids_dir = make_synthetic_bids(tmp_path, n_sessions=5)
    bad_cases = {
        "02": (None, 0.00510),
        "03": ("invalid", 0.00510),
        "04": (float("nan"), 0.00510),
    }
    for ses, (te1, te2) in bad_cases.items():
        pd_json = (
            bids_dir / "sub-01" / f"ses-{ses}" / "fmap" / f"sub-01_ses-{ses}_run-01_phasediff.json"
        )
        meta = json.loads(pd_json.read_text(encoding="utf-8"))
        meta["EchoTime1"] = te1
        meta["EchoTime2"] = te2
        pd_json.write_text(json.dumps(meta), encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        res = discover_subject_data(bids_dir, participant_label="01")
    assert [r.session for r in res.runs] == ["01", "05"]
    assert "skipping phasediff" in caplog.text.lower()


def test_multi_subject_prefix_collision_sub_01_and_sub_010(tmp_path):
    bids_dir = make_synthetic_bids(tmp_path, subject="01", n_sessions=2)
    make_synthetic_bids(bids_dir, subject="010", n_sessions=2)

    res_010 = discover_subject_data(bids_dir, participant_label="010")
    assert res_010.subject == "010"
    assert len(res_010.runs) == 2
    assert all("sub-010" in r.phasediff_path.parts for r in res_010.runs)
    assert all("sub-010_" in target for target in res_010.intended_for)

    res_01 = discover_subject_data(bids_dir, participant_label="01")
    assert res_01.subject == "01"
    assert len(res_01.runs) == 2
    assert all("sub-01" in r.phasediff_path.parts for r in res_01.runs)
    assert all("sub-01_" in target for target in res_01.intended_for)


def test_multi_subject_ignores_sourcedata_and_code_directories(tmp_path):
    bids_dir = make_synthetic_bids(tmp_path, subject="01", n_sessions=2)
    make_synthetic_bids(bids_dir, subject="010", n_sessions=2)
    # Place BIDS-like files inside sourcedata/ and code/ for both subjects; pybids must ignore them.
    make_synthetic_bids(bids_dir / "sourcedata", subject="01", n_sessions=2)
    make_synthetic_bids(bids_dir / "sourcedata", subject="010", n_sessions=2)
    make_synthetic_bids(bids_dir / "code", subject="010", n_sessions=2)

    for sub in ("010", "01"):
        res = discover_subject_data(bids_dir, participant_label=sub)
        assert res.subject == sub
        assert len(res.runs) == 2
        assert all("sourcedata" not in r.phasediff_path.parts for r in res.runs)
        assert all("code" not in r.phasediff_path.parts for r in res.runs)
        assert len(res.intended_for) == 2
        assert all(target.startswith("ses-") for target in res.intended_for)

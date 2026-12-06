"""End-to-end tests for the meanfieldmap pipeline orchestrator and CLI."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import nibabel as nib
import numpy as np
import pytest

from conftest import _save_float_nifti, _save_siemens_phasediff, _write_json, make_synthetic_bids
from meanfieldmap.cli import build_parser, main
from meanfieldmap.models import PipelineConfig
from meanfieldmap.phase import phasediff_to_radians
from meanfieldmap.pipeline import run_pipeline


def _eval_smooth_brain(
    shape: tuple[int, int, int],
    affine: np.ndarray,
    *,
    shift_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: float = 500.0,
    bold_contrast: bool = False,
) -> np.ndarray:
    """Create a smooth, anatomically structured phantom without hard binary step-edge aliasing."""
    ii, jj, kk = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    ijk = np.stack([ii, jj, kk], axis=-1).astype(np.float64)
    coords = ijk @ affine[:3, :3].T + affine[:3, 3]
    x = coords[..., 0] - shift_mm[0]
    y = coords[..., 1] - shift_mm[1]
    z = coords[..., 2] - shift_mm[2]
    r = np.sqrt((x / 18.0) ** 2 + (y / 20.0) ** 2 + (z / 16.0) ** 2)
    weight = 0.5 * (1.0 - np.tanh((r - 1.0) / 0.08))
    ventricle = np.exp(-(((x + 2.0) / 4.0) ** 2 + ((y - 3.0) / 4.5) ** 2 + (z / 5.5) ** 2))
    bright_lobe = np.exp(-(((x - 7.0) / 4.0) ** 2 + ((y + 5.0) / 4.0) ** 2 + ((z - 2.5) / 4.0) ** 2))
    base = scale * (0.65 + 0.35 * np.minimum(r, 1.0))
    if bold_contrast:
        signal = base * 0.7 + 140.0 * ventricle - 70.0 * bright_lobe
    else:
        signal = base - 180.0 * ventricle + 180.0 * bright_lobe
    return (weight * np.clip(signal, 25.0, None) + (1.0 - weight) * 5.0).astype(np.float32)


def _make_smooth_bids_with_shifted_bold_ref(bids_dir: Path, n_sessions: int = 4) -> tuple[Path, Path]:
    """Build a multi-session BIDS tree with smooth pial edges and a shifted 1.8 mm 4D BOLD reference."""
    bids_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        bids_dir / "dataset_description.json",
        {"Name": "Smooth Reference Test", "BIDSVersion": "1.9.0", "DatasetType": "raw"},
    )
    fmap_shape = (28, 28, 20)
    fmap_aff = np.diag([2.0, 2.0, 2.5, 1.0])
    fmap_aff[:3, 3] = [-27.0, -27.0, -24.0]

    bold_shape = (30, 30, 24)
    bold_aff = np.diag([1.8, 1.8, 1.8, 1.0])
    bold_aff[:3, 3] = [-26.0, -26.0, -21.0]

    ii, jj, kk = np.mgrid[0 : fmap_shape[0], 0 : fmap_shape[1], 0 : fmap_shape[2]]
    ijk = np.stack([ii, jj, kk], axis=-1).astype(np.float64)
    coords = ijk @ fmap_aff[:3, :3].T + fmap_aff[:3, 3]
    base_phase = (0.06 * coords[..., 0] + 0.05 * coords[..., 1] + 0.05 * coords[..., 2]).astype(np.float32)

    ref_bold_path: Path | None = None
    for ses_idx in range(1, n_sessions + 1):
        ses = f"{ses_idx:02d}"
        fmap_dir = bids_dir / "sub-01" / f"ses-{ses}" / "fmap"
        func_dir = bids_dir / "sub-01" / f"ses-{ses}" / "func"
        fmap_dir.mkdir(parents=True, exist_ok=True)
        func_dir.mkdir(parents=True, exist_ok=True)

        bold_rel = f"ses-{ses}/func/sub-01_ses-{ses}_task-rest_run-01_bold.nii.gz"
        bold_3d = _eval_smooth_brain(bold_shape, bold_aff, shift_mm=(2.0, -1.5, 1.5), bold_contrast=True)
        bold_4d = np.repeat(bold_3d[..., np.newaxis], 2, axis=3)
        bold_path = bids_dir / "sub-01" / bold_rel
        _save_float_nifti(bold_path, bold_4d, bold_aff)
        _write_json(
            func_dir / f"sub-01_ses-{ses}_task-rest_run-01_bold.json",
            {"RepetitionTime": 1.6, "EchoTime": 0.022, "PhaseEncodingDirection": "j-", "TotalReadoutTime": 0.05, "TaskName": "rest"},
        )
        if ses_idx == 1:
            ref_bold_path = bold_path

        shift_mm = (0.6 * (ses_idx - 2), -0.4 * (ses_idx - 2), 0.5 * (ses_idx - 2))
        mag1 = _eval_smooth_brain(fmap_shape, fmap_aff, shift_mm=shift_mm, scale=500.0 + 25.0 * ses_idx)
        stem = f"sub-01_ses-{ses}_run-01"
        _save_siemens_phasediff(fmap_dir / f"{stem}_phasediff.nii.gz", base_phase + 0.25 * ses_idx, fmap_aff)
        _write_json(
            fmap_dir / f"{stem}_phasediff.json",
            {"EchoTime1": 0.00408, "EchoTime2": 0.00510, "IntendedFor": [bold_rel], "Manufacturer": "Siemens"},
        )
        _save_float_nifti(fmap_dir / f"{stem}_magnitude1.nii.gz", mag1, fmap_aff)
        _write_json(fmap_dir / f"{stem}_magnitude1.json", {"EchoTime": 0.00408, "Manufacturer": "Siemens"})
        _save_float_nifti(fmap_dir / f"{stem}_magnitude2.nii.gz", mag1 * 0.75, fmap_aff)
        _write_json(fmap_dir / f"{stem}_magnitude2.json", {"EchoTime": 0.00510, "Manufacturer": "Siemens"})

    assert ref_bold_path is not None
    return bids_dir, ref_bold_path


def test_cli_end_to_end_sparse_overlay_with_injected_outlier(tmp_path: Path) -> None:
    bids_dir = make_synthetic_bids(
        tmp_path / "bids",
        n_sessions=4,
        inject_phase_outlier_session="04",
    )
    ses1_json_before = (
        bids_dir / "sub-01" / "ses-01" / "fmap" / "sub-01_ses-01_run-01_phasediff.json"
    ).read_text(encoding="utf-8")

    out_dir = tmp_path / "out"
    rc = main(
        [
            str(bids_dir),
            "--participant-label",
            "sub-01",
            "--output-dir",
            str(out_dir),
            "--session-label",
            "ses-meanfmap",
            "--voxel-size",
            "2.0",
        ]
    )
    assert rc == 0

    fmap_dir = out_dir / "sub-01" / "ses-meanfmap" / "fmap"
    pd_path = fmap_dir / "sub-01_ses-meanfmap_phasediff.nii.gz"
    mag1_path = fmap_dir / "sub-01_ses-meanfmap_magnitude1.nii.gz"
    mag2_path = fmap_dir / "sub-01_ses-meanfmap_magnitude2.nii.gz"
    assert pd_path.exists()
    assert mag1_path.exists()
    assert mag2_path.exists()

    # Sparse overlay must not pollute out_dir root or raw bids_dir.
    assert not (out_dir / "dataset_description.json").exists()
    assert not (bids_dir / "sub-01" / "ses-meanfmap").exists()
    assert (
        bids_dir / "sub-01" / "ses-01" / "fmap" / "sub-01_ses-01_run-01_phasediff.json"
    ).read_text(encoding="utf-8") == ses1_json_before

    # Check target resolution is 2.0 mm isotropic.
    pd_img = nib.load(pd_path)
    np.testing.assert_allclose(nib.affines.voxel_sizes(pd_img.affine), [2.0, 2.0, 2.0], atol=1e-4)

    deriv_root = out_dir / "derivatives" / "meanfieldmap"
    assert (deriv_root / "dataset_description.json").exists()
    report_html = (deriv_root / "sub-01_ses-meanfmap_report.html").read_text(encoding="utf-8")
    assert "DRY RUN" not in report_html
    assert "BIDS SESSION WRITTEN" in report_html
    assert "sdcflows Verified" in report_html

    qc_sub = deriv_root / "sub-01"
    bids_filter = json.loads(
        (qc_sub / "sub-01_ses-meanfmap_bids_filter.json").read_text(encoding="utf-8")
    )
    assert bids_filter == {"fmap": {"datatype": "fmap", "session": "meanfmap"}}
    assert (qc_sub / "sub-01_ses-meanfmap_desc-qc_report.png").exists()
    assert (qc_sub / "sub-01_ses-meanfmap_desc-qc_montage.png").exists()

    tsv_text = (qc_sub / "sub-01_ses-meanfmap_desc-qc_metrics.tsv").read_text(encoding="utf-8")
    assert "outlier" in tsv_text
    assert "included" in tsv_text


def test_cli_dry_run_writes_qc_and_html_but_no_bids_session(tmp_path: Path) -> None:
    bids_dir = make_synthetic_bids(tmp_path / "bids", n_sessions=3)
    out_dir = tmp_path / "out_dry"
    rc = main([str(bids_dir), "-p", "01", "-o", str(out_dir), "--voxel-size", "2.0", "--dry-run"])
    assert rc == 0
    assert not (out_dir / "sub-01" / "ses-meanfmap").exists()

    deriv_root = out_dir / "derivatives" / "meanfieldmap"
    assert (deriv_root / "dataset_description.json").exists()
    html = (deriv_root / "sub-01_ses-meanfmap_report.html").read_text(encoding="utf-8")
    assert "DRY RUN" in html
    assert "was written" not in html
    assert "without <code>--dry-run</code>" in html
    assert (deriv_root / "sub-01" / "sub-01_ses-meanfmap_bids_filter.json").exists()
    assert (deriv_root / "sub-01" / "sub-01_ses-meanfmap_desc-qc_metrics.tsv").exists()
    assert (deriv_root / "sub-01" / "sub-01_ses-meanfmap_desc-qc_report.png").exists()
    assert (deriv_root / "sub-01" / "sub-01_ses-meanfmap_desc-qc_montage.png").exists()


def test_cli_mutually_exclusive_voxel_size_and_reference(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        main(
            [
                str(tmp_path),
                "-p",
                "01",
                "--voxel-size",
                "1.0",
                "--reference",
                str(tmp_path / "ref.nii.gz"),
            ]
        )
    assert exc.value.code != 0


def test_pipeline_fail_fast_overwrite_and_clean_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bids_dir = make_synthetic_bids(tmp_path / "bids", n_sessions=3)
    out_dir = tmp_path / "out"
    existing_fmap = out_dir / "sub-01" / "ses-meanfmap" / "fmap"
    existing_fmap.mkdir(parents=True)
    stale_marker = existing_fmap / "stale_file.nii.gz"
    stale_marker.write_text("stale", encoding="utf-8")

    # Overwrite check must fail fast before registration runs.
    import meanfieldmap.registration as reg_mod

    def _boom(*args, **kwargs):  # pragma: no cover - must not be reached
        raise AssertionError("Registration should not run when overwrite check fails")

    monkeypatch.setattr(reg_mod, "build_unbiased_template_and_register", _boom)

    cfg = PipelineConfig(
        bids_dir=bids_dir,
        participant_label="01",
        output_dir=out_dir,
        voxel_size=2.0,
        overwrite=False,
    )
    with pytest.raises(FileExistsError):
        run_pipeline(cfg)

    # CLI returns non-zero when output exists without --overwrite.
    assert main([str(bids_dir), "-p", "01", "-o", str(out_dir), "--voxel-size", "2.0"]) == 1

    # Restore registration and verify --overwrite cleans stale files.
    # Relax min-mag-corr on the coarse 24x24x16 binary phantom to avoid ANTs multi-thread boundary jitter.
    monkeypatch.undo()
    assert (
        main(
            [
                str(bids_dir),
                "-p",
                "01",
                "-o",
                str(out_dir),
                "--voxel-size",
                "2.0",
                "--min-mag-corr",
                "0.5",
                "--overwrite",
            ]
        )
        == 0
    )
    assert not stale_marker.exists()
    assert (existing_fmap / "sub-01_ses-meanfmap_phasediff.nii.gz").exists()


def test_cli_manual_exclude_custom_qc_dir_and_reference(tmp_path: Path) -> None:
    bids_dir, ref_bold = _make_smooth_bids_with_shifted_bold_ref(tmp_path / "bids", n_sessions=4)
    out_dir = tmp_path / "out_ref"
    custom_qc_dir = tmp_path / "custom_qc"

    rc = main(
        [
            str(bids_dir),
            "-p",
            "01",
            "-o",
            str(out_dir),
            "--qc-dir",
            str(custom_qc_dir),
            "--reference",
            str(ref_bold),
            "--exclude",
            "ses-04_run-01",
        ]
    )
    assert rc == 0

    # Custom qc_dir receives report and QC files; default derivatives_root is not created.
    assert not (out_dir / "derivatives" / "meanfieldmap" / "dataset_description.json").exists()
    assert (custom_qc_dir / "sub-01_ses-meanfmap_report.html").exists()
    assert (custom_qc_dir / "sub-01_ses-meanfmap_bids_filter.json").exists()
    assert (custom_qc_dir / "sub-01_ses-meanfmap_desc-qc_report.png").exists()
    assert (custom_qc_dir / "sub-01_ses-meanfmap_desc-qc_montage.png").exists()

    tsv_path = custom_qc_dir / "sub-01_ses-meanfmap_desc-qc_metrics.tsv"
    with tsv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    by_ses = {row["session"]: row for row in rows}
    assert by_ses["04"]["status"] == "excluded"
    assert by_ses["04"]["reason"] == "manual_exclude"
    assert by_ses["04"]["mag_corr"] == "n/a"
    assert by_ses["04"]["phase_rmse_rad"] == "n/a"
    assert sum(row["status"] == "included" for row in rows) == 3

    # Output phasediff matches exact 3D shape and affine of 4D reference BOLD.
    ref_img = nib.load(ref_bold)
    pd_img = nib.load(out_dir / "sub-01" / "ses-meanfmap" / "fmap" / "sub-01_ses-meanfmap_phasediff.nii.gz")
    assert pd_img.shape == ref_img.shape[:3]
    np.testing.assert_allclose(pd_img.affine, ref_img.affine, atol=1e-5)


def test_pipeline_threads_inlier_metadata_and_phase_centering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", raising=False)
    bids_dir = make_synthetic_bids(
        tmp_path / "bids",
        n_sessions=4,
        inject_phase_outlier_session="04",
    )

    # Give clean sessions shared ManufacturersModelName="Terra", and outlier session "Other".
    for ses in ("01", "02", "03", "04"):
        json_path = bids_dir / "sub-01" / f"ses-{ses}" / "fmap" / f"sub-01_ses-{ses}_run-01_phasediff.json"
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        meta["ManufacturersModelName"] = "OtherModel" if ses == "04" else "Terra"
        json_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out"
    config = PipelineConfig(
        bids_dir=bids_dir,
        participant_label="sub-01",
        output_dir=out_dir,
        voxel_size=2.0,
        threads=2,
    )
    result = run_pipeline(config)

    assert os.environ.get("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS") == "2"
    assert result.sdcflows_verified is True
    assert sum(m.status == "included" for m in result.metrics) == 3
    assert sum(m.status == "outlier" for m in result.metrics) == 1

    # Shared scanner metadata reflects inliers only (includes ManufacturersModelName="Terra").
    pd_meta = json.loads(result.output_files["phasediff_json"].read_text(encoding="utf-8"))
    assert pd_meta["ManufacturersModelName"] == "Terra"

    # Output phasediff round-trips cleanly and has circular mean near 0 rad inside foreground.
    rad, _ = phasediff_to_radians(result.output_files["phasediff"])
    mag1 = np.asarray(nib.load(result.output_files["magnitude1"]).get_fdata())
    fg = mag1 > 10.0
    assert fg.any()
    mean_ang = float(np.angle(np.mean(np.exp(1j * rad[fg]))))
    assert abs(mean_ang) < 0.1


def test_parser_defaults_and_console_script_help() -> None:
    parser = build_parser()
    args_default = parser.parse_args(["/tmp/bids", "-p", "07"])
    assert args_default.voxel_size == 1.0
    assert args_default.reference is None
    assert args_default.session_label == "meanfmap"

    proc = subprocess.run(
        [sys.executable, "-m", "meanfieldmap.cli", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--participant-label" in proc.stdout
    assert "--bids-filter-file" not in proc.stdout  # CLI uses --voxel-size/--reference/etc.
    assert "--voxel-size" in proc.stdout
    assert "--reference" in proc.stdout


@pytest.mark.parametrize(
    "bad_args",
    [
        ["--threads", "0"],
        ["--phase-z-thresh", "-1"],
        ["--phase-z-thresh", "nan"],
        ["--mag-z-thresh", "0"],
        ["--min-mag-corr", "1.5"],
        ["--min-fov-overlap", "-0.1"],
        ["--voxel-size", "nan"],
        ["--min-inliers", "0"],
    ],
)
def test_cli_invalid_numeric_bounds_return_exit_code_1(
    tmp_path: Path, bad_args: list[str]
) -> None:
    rc = main([str(tmp_path), "-p", "01", *bad_args])
    assert rc == 1


def test_cli_corrupt_reference_file_returns_exit_code_1(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    bids_dir = make_synthetic_bids(tmp_path / "bids", n_sessions=2)
    out_dir = tmp_path / "out_corrupt_ref"
    corrupt_ref = tmp_path / "corrupt_ref.nii.gz"
    corrupt_ref.write_bytes(b"not a valid nifti file")

    with caplog.at_level("ERROR"):
        rc = main(
            [
                str(bids_dir),
                "-p",
                "01",
                "-o",
                str(out_dir),
                "--reference",
                str(corrupt_ref),
            ]
        )
    assert rc == 1
    assert caplog.text.strip() != ""


def test_cli_permission_error_returns_exit_code_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def _deny(*args, **kwargs):
        raise PermissionError(f"Permission denied: {tmp_path}")

    monkeypatch.setattr("meanfieldmap.pipeline.run_pipeline", _deny)
    with caplog.at_level("ERROR"):
        rc = main([str(tmp_path), "-p", "01"])
    assert rc == 1
    assert "Permission denied" in caplog.text

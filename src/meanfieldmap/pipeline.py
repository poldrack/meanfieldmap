"""End-to-end pipeline orchestrator for meanfieldmap."""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
import tempfile

import nibabel as nib
import numpy as np

from meanfieldmap.discovery import discover_subject_data
from meanfieldmap.models import FieldmapRun, PipelineConfig, PipelineResult, RunMetrics
from meanfieldmap.phase import normalize_magnitudes, phasediff_to_radians

logger = logging.getLogger(__name__)


def _load_3d_array(path: Path) -> tuple[nib.Nifti1Image, np.ndarray]:
    """Load a 3D (or singleton-4D) NIfTI image and return ``(img, float32_3d_array)``."""
    img = nib.load(path)
    data = np.asarray(img.get_fdata(dtype=np.float32))
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"Expected 3D NIfTI image at {path}, got shape {data.shape}")
    return img, data


def _load_and_normalize_inputs(
    runs: list[FieldmapRun],
) -> tuple[list[nib.Nifti1Image], list[np.ndarray], list[np.ndarray | None], list[np.ndarray]]:
    """Load phasediff radians and normalized magnitude1/magnitude2 arrays for candidate runs."""
    mag1_niftis: list[nib.Nifti1Image] = []
    mag1_arrays: list[np.ndarray] = []
    mag2_arrays: list[np.ndarray | None] = []
    phase_arrays: list[np.ndarray] = []

    for run in runs:
        mag1_img, mag1_arr = _load_3d_array(run.magnitude1_path)
        phase_arr, _ = phasediff_to_radians(run.phasediff_path)
        if phase_arr.ndim == 4 and phase_arr.shape[3] == 1:
            phase_arr = phase_arr[..., 0]
        if phase_arr.shape != mag1_arr.shape:
            raise ValueError(
                f"Run {run.run_id!r} phasediff shape {phase_arr.shape} does not match "
                f"magnitude1 shape {mag1_arr.shape}"
            )

        mag2_arr: np.ndarray | None = None
        if run.magnitude2_path is not None:
            _, mag2_arr = _load_3d_array(run.magnitude2_path)
            if mag2_arr.shape != mag1_arr.shape:
                raise ValueError(
                    f"Run {run.run_id!r} magnitude2 shape {mag2_arr.shape} does not match "
                    f"magnitude1 shape {mag1_arr.shape}"
                )

        mag1_niftis.append(mag1_img)
        mag1_arrays.append(mag1_arr)
        mag2_arrays.append(mag2_arr)
        phase_arrays.append(phase_arr)

    norm_mag1, norm_mag2, _, _ = normalize_magnitudes(mag1_arrays, mag2_arrays)
    return mag1_niftis, norm_mag1, norm_mag2, phase_arrays


def _append_excluded_metrics(
    run_metrics: list[RunMetrics],
    excluded_runs: list[tuple[FieldmapRun, str]],
) -> list[RunMetrics]:
    """Append manually excluded runs with NaN numeric metrics for QC TSV/HTML reporting."""
    combined = list(run_metrics)
    for excluded_run, excl_reason in excluded_runs:
        combined.append(
            RunMetrics(
                run_id=excluded_run.run_id,
                session=excluded_run.session,
                run=excluded_run.run,
                filename=excluded_run.phasediff_path.name,
                delta_te_s=excluded_run.delta_te,
                mag_corr=math.nan,
                mag_z=math.nan,
                phase_rmse_rad=math.nan,
                phase_z=math.nan,
                global_phase_offset_rad=math.nan,
                fov_overlap=math.nan,
                status="excluded",
                reason=excl_reason or "manual_exclude",
            )
        )
    return combined


def run_pipeline(config: PipelineConfig) -> PipelineResult:
    """Execute the full meanfieldmap discovery, registration, QC, and BIDS export pipeline."""
    if config.threads is not None:
        if config.threads < 1:
            raise ValueError(f"threads must be >= 1, got {config.threads}")
        # Must be set before importing registration/ants so ITK picks up the requested thread count.
        os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(config.threads)

    if config.min_inliers < 1:
        raise ValueError(f"min_inliers must be >= 1, got {config.min_inliers}")

    subject = config.participant_label
    session_label = config.session_label
    output_dir = Path(config.output_dir) if config.output_dir is not None else Path(config.bids_dir)

    fmap_dir = output_dir / f"sub-{subject}" / f"ses-{session_label}" / "fmap"
    if not config.dry_run and not config.overwrite and (fmap_dir.exists() or fmap_dir.is_symlink()):
        raise FileExistsError(
            f"Target fieldmap directory already exists: {fmap_dir}. "
            "Pass overwrite=True (--overwrite) to replace it."
        )

    if config.reference is not None and not Path(config.reference).is_file():
        raise FileNotFoundError(f"Reference image does not exist: {config.reference}")

    # Lazy imports ensure ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS is applied before ants loads.
    from meanfieldmap.averaging import compute_final_averages, resample_runs_complex
    from meanfieldmap.bids_io import (
        verify_with_sdcflows,
        write_bids_filter,
        write_bids_session,
        write_derivatives_description,
    )
    from meanfieldmap.outliers import detect_outliers
    from meanfieldmap.qc import (
        generate_html_report,
        generate_qc_figures,
        write_qc_metrics_tsv,
    )
    from meanfieldmap.registration import build_unbiased_template_and_register

    logger.info("Discovering BIDS fieldmaps and BOLD targets for sub-%s in %s", subject, config.bids_dir)
    discovery = discover_subject_data(
        bids_dir=config.bids_dir,
        participant_label=subject,
        session_label=session_label,
        sessions=config.sessions,
        exclude=config.exclude,
        min_runs=config.min_inliers,
    )
    logger.info(
        "Discovered %d candidate phasediff run(s) (%d manually excluded) and %d IntendedFor BOLD target(s) "
        "(TE1=%.6g s, TE2=%.6g s, DeltaTE=%.6g s).",
        len(discovery.runs),
        len(discovery.excluded_runs),
        len(discovery.intended_for),
        discovery.echo_time1,
        discovery.echo_time2,
        discovery.delta_te,
    )

    mag1_niftis, norm_mag1, norm_mag2, phase_arrays = _load_and_normalize_inputs(discovery.runs)
    native_shape = (
        int(mag1_niftis[0].shape[0]),
        int(mag1_niftis[0].shape[1]),
        int(mag1_niftis[0].shape[2]),
    )
    native_voxel_sizes = tuple(float(v) for v in nib.affines.voxel_sizes(mag1_niftis[0].affine)[:3])

    derivatives_root = output_dir / "derivatives" / "meanfieldmap"
    qc_dir = Path(config.qc_dir) if config.qc_dir is not None else (derivatives_root / f"sub-{subject}")
    report_path = (
        (Path(config.qc_dir) / f"sub-{subject}_ses-{session_label}_report.html")
        if config.qc_dir is not None
        else (derivatives_root / f"sub-{subject}_ses-{session_label}_report.html")
    )

    with tempfile.TemporaryDirectory(prefix="meanfieldmap_work_") as tmp_dir:
        work_dir = Path(tmp_dir)
        logger.info("Building unbiased rigid-body template across %d run(s)...", len(discovery.runs))
        reg_result = build_unbiased_template_and_register(
            run_ids=[r.run_id for r in discovery.runs],
            mag1_images=mag1_niftis,
            work_dir=work_dir,
            voxel_size=config.voxel_size,
            reference_path=config.reference,
        )
        target_voxel_sizes = tuple(
            float(v) for v in nib.affines.voxel_sizes(reg_result.target_affine)[:3]
        )

        logger.info(
            "Resampling magnitude and complex phase volumes onto target grid %s (%.2fx%.2fx%.2f mm)...",
            reg_result.target_shape,
            *target_voxel_sizes,
        )
        cache = resample_runs_complex(
            runs=discovery.runs,
            norm_mag1=norm_mag1,
            norm_mag2=norm_mag2,
            phase_rad=phase_arrays,
            target_grid_path=reg_result.target_grid_path,
            transforms=reg_result.transforms,
            work_dir=work_dir,
        )

        run_metrics, final_offsets = detect_outliers(
            runs=discovery.runs,
            cache=cache,
            brain_mask=reg_result.brain_mask,
            phase_z_thresh=config.phase_z_thresh,
            mag_z_thresh=config.mag_z_thresh,
            min_mag_corr=config.min_mag_corr,
            min_fov_overlap=config.min_fov_overlap,
            disable_filter=config.no_outlier_filter,
            min_inliers=config.min_inliers,
        )

        inlier_ids = [m.run_id for m in run_metrics if m.status == "included"]
        inlier_set = set(inlier_ids)
        inlier_runs = [r for r in discovery.runs if r.run_id in inlier_set]
        logger.info(
            "Outlier detection complete: %d included, %d flagged outlier(s).",
            len(inlier_runs),
            len(run_metrics) - len(inlier_runs),
        )

        avg = compute_final_averages(
            cache=cache,
            inlier_ids=inlier_ids,
            phase_offsets=final_offsets,
            min_coverage_fraction=config.min_coverage_fraction,
            brain_mask=reg_result.brain_mask,
        )
        metrics = _append_excluded_metrics(run_metrics, discovery.excluded_runs)

        qc_files: dict[str, Path] = {}
        if config.qc_dir is None:
            qc_files["dataset_description"] = write_derivatives_description(derivatives_root)
        bids_filter_path = write_bids_filter(qc_dir, subject, session_label)
        qc_files["bids_filter"] = bids_filter_path
        qc_files["qc_tsv"] = write_qc_metrics_tsv(qc_dir, subject, session_label, metrics)
        qc_figure_path, montage_figure_path = generate_qc_figures(
            qc_dir=qc_dir,
            subject=subject,
            session_label=session_label,
            avg=avg,
            brain_mask=reg_result.brain_mask,
            metrics=metrics,
            cache=cache,
            phase_offsets=final_offsets,
            phase_z_thresh=config.phase_z_thresh,
            mag_z_thresh=config.mag_z_thresh,
            min_mag_corr=config.min_mag_corr,
            min_fov_overlap=config.min_fov_overlap,
        )
        qc_files["qc_figure"] = qc_figure_path
        qc_files["qc_montage"] = montage_figure_path

    def _emit_report(verified_flag: bool | None) -> Path:
        return generate_html_report(
            report_path=report_path,
            subject=subject,
            session_label=session_label,
            config=config,
            discovery=discovery,
            avg=avg,
            target_shape=reg_result.target_shape,
            target_voxel_sizes=target_voxel_sizes,
            native_shape=native_shape,
            native_voxel_sizes=native_voxel_sizes,
            metrics=metrics,
            qc_figure_path=qc_figure_path,
            montage_figure_path=montage_figure_path,
            bids_filter_path=bids_filter_path,
            sdcflows_verified=verified_flag,
        )

    output_files: dict[str, Path] = {}
    sdcflows_verified: bool | None = None
    if not config.dry_run:
        output_files = write_bids_session(
            output_dir=output_dir,
            subject=subject,
            session_label=session_label,
            avg=avg,
            target_affine=reg_result.target_affine,
            discovery=discovery,
            overwrite=config.overwrite,
            inlier_runs=inlier_runs,
        )
        try:
            sdcflows_verified = verify_with_sdcflows(
                bids_dir=config.bids_dir,
                output_dir=output_dir,
                subject=subject,
                session_label=session_label,
                bids_filter_path=bids_filter_path,
                expected_intended_for=discovery.intended_for,
            )
        except Exception:
            _emit_report(False)
            raise
        logger.info("sdcflows find_estimators verification passed for sub-%s ses-%s.", subject, session_label)
    else:
        logger.info("Dry run enabled; skipped writing BIDS ses-%s directory.", session_label)

    qc_files["html_report"] = _emit_report(sdcflows_verified)
    logger.info("Wrote QC report to %s", qc_files["html_report"])

    return PipelineResult(
        config=config,
        discovery=discovery,
        metrics=metrics,
        output_files=output_files,
        qc_files=qc_files,
        sdcflows_verified=sdcflows_verified,
    )

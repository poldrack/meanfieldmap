"""Tests for QC metrics TSV, multi-panel QC figures, and self-contained HTML report."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np
import pytest

from meanfieldmap.averaging import AveragingResult, ResampledRunCache
from meanfieldmap.models import (
    DiscoveryResult,
    FieldmapRun,
    PipelineConfig,
    RunMetrics,
)
from meanfieldmap.qc import (
    _plot_diagnostic_panel,
    generate_html_report,
    generate_qc_figures,
    write_qc_metrics_tsv,
)


def _make_sample_run(
    tmp_path: Path,
    *,
    session: str,
    run: str | None,
    include_mag2: bool = True,
) -> FieldmapRun:
    run_part = f"_run-{run}" if run is not None else ""
    stem = f"sub-01_ses-{session}{run_part}"
    fmap_dir = tmp_path / "bids" / "sub-01" / f"ses-{session}" / "fmap"
    fmap_dir.mkdir(parents=True, exist_ok=True)
    pd_path = fmap_dir / f"{stem}_phasediff.nii.gz"
    pd_json = fmap_dir / f"{stem}_phasediff.json"
    m1_path = fmap_dir / f"{stem}_magnitude1.nii.gz"
    m1_json = fmap_dir / f"{stem}_magnitude1.json"
    m2_path = fmap_dir / f"{stem}_magnitude2.nii.gz" if include_mag2 else None
    m2_json = fmap_dir / f"{stem}_magnitude2.json" if include_mag2 else None
    run_id = f"ses-{session}{run_part}"
    return FieldmapRun(
        run_id=run_id,
        session=session,
        run=run,
        phasediff_path=pd_path,
        phasediff_json_path=pd_json,
        magnitude1_path=m1_path,
        magnitude1_json_path=m1_json,
        magnitude2_path=m2_path,
        magnitude2_json_path=m2_json,
        echo_time1=0.00408,
        echo_time2=0.00510,
        delta_te=0.00102,
        metadata={"EchoTime1": 0.00408, "EchoTime2": 0.00510, "Manufacturer": "Siemens"},
        mag1_metadata={"EchoTime": 0.00408},
        mag2_metadata={"EchoTime": 0.00510} if include_mag2 else None,
    )


def _make_synthetic_qc_inputs(
    tmp_path: Path,
    *,
    include_excluded_run: bool = True,
    include_mag2: bool = True,
    mag2_omitted_reason: str | None = None,
) -> tuple[
    DiscoveryResult,
    AveragingResult,
    np.ndarray,
    list[RunMetrics],
    ResampledRunCache,
    dict[str, float],
]:
    shape = (24, 24, 16)
    affine = np.eye(4, dtype=np.float64)
    zz, yy, xx = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    brain_mask = (((zz - 11.5) / 7.5) ** 2 + ((yy - 11.5) / 8.0) ** 2 + ((xx - 7.5) / 5.5) ** 2) <= 1.0

    base_mag = np.where(brain_mask, 1.0 + 0.15 * np.sin(zz * 0.4), 0.0).astype(np.float32)
    base_phase = np.where(
        brain_mask,
        0.15 * (zz - 11.5) + 0.10 * (yy - 11.5),
        0.0,
    ).astype(np.float64)

    runs = [
        _make_sample_run(tmp_path, session="01", run="01", include_mag2=include_mag2),
        _make_sample_run(tmp_path, session="02", run="01", include_mag2=include_mag2),
        _make_sample_run(tmp_path, session="03", run=None, include_mag2=include_mag2),
    ]
    excluded_run = _make_sample_run(tmp_path, session="04", run="01", include_mag2=include_mag2)

    cache_dir = tmp_path / "work" / "resampled"
    cache_dir.mkdir(parents=True, exist_ok=True)
    run_files: dict[str, Path] = {}
    has_mag2_map: dict[str, bool] = {}

    offsets = {runs[0].run_id: 0.25, runs[1].run_id: -0.35}
    for idx, run in enumerate(runs):
        theta = offsets.get(run.run_id, 1.1)
        phi = base_phase + theta + (0.8 if idx == 2 else 0.0)
        real = (base_mag * np.cos(phi)).astype(np.float32)
        imag = (base_mag * np.sin(phi)).astype(np.float32)
        valid_fov = np.ones(shape, dtype=np.float32)
        if idx == 2:
            valid_fov[:6, :, :] = 0.0
        npz_path = cache_dir / f"r{idx:04d}.npz"
        payload: dict[str, np.ndarray] = {
            "mag1": base_mag,
            "real": real,
            "imag": imag,
            "valid_fov": valid_fov,
        }
        if include_mag2:
            payload["mag2"] = (base_mag * 0.8).astype(np.float32)
        np.savez(npz_path, **payload)
        run_files[run.run_id] = npz_path
        has_mag2_map[run.run_id] = include_mag2

    cache = ResampledRunCache(
        cache_dir=cache_dir,
        run_ids=[r.run_id for r in runs],
        run_files=run_files,
        has_mag2_map=has_mag2_map,
        target_shape=shape,
        target_affine=affine,
    )

    avg = AveragingResult(
        mean_mag1=base_mag,
        mean_mag2=(base_mag * 0.8).astype(np.float32) if include_mag2 else None,
        mean_phase_rad=np.angle(np.exp(1j * base_phase)).astype(np.float32),
        coverage_weight=np.where(brain_mask, 2.0, 1.0).astype(np.float32),
        valid_mask=np.ones(shape, dtype=bool),
        mag2_omitted_reason=mag2_omitted_reason,
    )

    metrics = [
        RunMetrics(
            run_id=runs[0].run_id,
            session=runs[0].session,
            run=runs[0].run,
            filename=runs[0].phasediff_path.name,
            delta_te_s=0.00102,
            mag_corr=0.985,
            mag_z=0.5,
            phase_rmse_rad=0.045,
            phase_z=-0.2,
            global_phase_offset_rad=0.25,
            fov_overlap=1.0,
            status="included",
            reason="",
        ),
        RunMetrics(
            run_id=runs[1].run_id,
            session=runs[1].session,
            run=runs[1].run,
            filename=runs[1].phasediff_path.name,
            delta_te_s=0.00102,
            mag_corr=0.978,
            mag_z=-0.4,
            phase_rmse_rad=0.052,
            phase_z=0.3,
            global_phase_offset_rad=-0.35,
            fov_overlap=0.99,
            status="included",
            reason="",
        ),
        RunMetrics(
            run_id=runs[2].run_id,
            session=runs[2].session,
            run=runs[2].run,
            filename=runs[2].phasediff_path.name,
            delta_te_s=0.00102,
            mag_corr=0.520,
            mag_z=-6.2,
            phase_rmse_rad=0.890,
            phase_z=7.4,
            global_phase_offset_rad=1.1,
            fov_overlap=0.72,
            status="outlier",
            reason="phase_z=7.40>3.50; mag_corr=0.520<0.70; fov_overlap=0.720<0.80",
        ),
    ]
    excluded_list: list[tuple[FieldmapRun, str]] = []
    if include_excluded_run:
        excluded_list.append((excluded_run, "manual_exclude"))
        metrics.append(
            RunMetrics(
                run_id=excluded_run.run_id,
                session=excluded_run.session,
                run=excluded_run.run,
                filename=excluded_run.phasediff_path.name,
                delta_te_s=0.00102,
                mag_corr=float("nan"),
                mag_z=float("nan"),
                phase_rmse_rad=float("nan"),
                phase_z=float("nan"),
                global_phase_offset_rad=float("nan"),
                fov_overlap=float("nan"),
                status="excluded",
                reason="manual_exclude",
            )
        )

    discovery = DiscoveryResult(
        subject="01",
        runs=runs,
        excluded_runs=excluded_list,
        intended_for=["ses-01/func/sub-01_ses-01_task-rest_run-01_bold.nii.gz"],
        echo_time1=0.00408,
        echo_time2=0.00510,
        delta_te=0.00102,
    )
    return discovery, avg, brain_mask, metrics, cache, offsets


def test_qc_tsv_figure_and_self_contained_html_report(tmp_path: Path) -> None:
    discovery, avg, brain_mask, sample_metrics, cache, offsets = _make_synthetic_qc_inputs(tmp_path)
    qc_dir = tmp_path / "derivatives" / "meanfieldmap" / "sub-01"

    tsv_path = write_qc_metrics_tsv(qc_dir, "01", "meanfmap", sample_metrics)
    assert tsv_path == qc_dir / "sub-01_ses-meanfmap_desc-qc_metrics.tsv"
    lines = tsv_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 + len(sample_metrics)
    header = lines[0].split("\t")
    assert header == [
        "session",
        "run",
        "filename",
        "delta_te_s",
        "mag_corr",
        "mag_z",
        "phase_rmse_rad",
        "phase_z",
        "global_phase_offset_rad",
        "fov_overlap",
        "status",
        "reason",
    ]
    # Run=None and NaN metrics for excluded run should serialize cleanly as "n/a"
    ses03_cols = lines[3].split("\t")
    assert ses03_cols[1] == "n/a"
    assert ses03_cols[10] == "outlier"
    excluded_cols = lines[4].split("\t")
    assert excluded_cols[4] == "n/a"
    assert excluded_cols[10] == "excluded"
    assert excluded_cols[11] == "manual_exclude"

    fig_path, montage_path = generate_qc_figures(
        qc_dir,
        "01",
        "meanfmap",
        avg,
        brain_mask,
        sample_metrics,
        cache,
        offsets,
        3.5,
        3.5,
        0.70,
        0.80,
    )
    assert fig_path == qc_dir / "sub-01_ses-meanfmap_desc-qc_report.png"
    assert montage_path == qc_dir / "sub-01_ses-meanfmap_desc-qc_montage.png"
    assert fig_path.exists() and fig_path.stat().st_size > 1000
    assert montage_path.exists() and montage_path.stat().st_size > 1000
    assert fig_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert montage_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(plt.get_fignums()) == 0

    bids_filter_path = qc_dir / "sub-01_ses-meanfmap_bids_filter.json"
    bids_filter_path.write_text('{"fmap": {"datatype": "fmap", "session": "meanfmap"}}\n')

    config = PipelineConfig(
        bids_dir=tmp_path / "bids",
        participant_label="01",
        output_dir=tmp_path / "out",
        dry_run=False,
    )
    report_path = tmp_path / "derivatives" / "meanfieldmap" / "sub-01_ses-meanfmap_report.html"
    written_report = generate_html_report(
        report_path=report_path,
        subject="01",
        session_label="meanfmap",
        config=config,
        discovery=discovery,
        avg=avg,
        target_shape=(24, 24, 16),
        target_voxel_sizes=(1.0, 1.0, 1.0),
        native_shape=(24, 24, 16),
        native_voxel_sizes=(2.0, 2.0, 3.0),
        metrics=sample_metrics,
        qc_figure_path=fig_path,
        montage_figure_path=montage_path,
        bids_filter_path=bids_filter_path,
        sdcflows_verified=True,
    )
    assert written_report == report_path
    html = report_path.read_text(encoding="utf-8")
    assert html.count("data:image/png;base64,") >= 2
    assert "http://" not in html and "https://" not in html
    assert "sub-01" in html and "ses-meanfmap" in html
    assert "--bids-filter-file" in html
    assert str(bids_filter_path) in html
    assert "outlier" in html.lower()
    assert "excluded" in html.lower()
    assert "DRY RUN" not in html
    assert "0.00408" in html and "0.0051" in html
    assert "n/a" in html


def test_html_report_dry_run_mag2_omitted_and_html_escaping(tmp_path: Path) -> None:
    discovery, avg, brain_mask, sample_metrics, cache, offsets = _make_synthetic_qc_inputs(
        tmp_path,
        include_excluded_run=False,
        include_mag2=False,
        mag2_omitted_reason="magnitude2 missing in 1/2 inlier run(s): ses-02_run-01",
    )
    injected_metrics = list(sample_metrics)
    injected_metrics[0] = RunMetrics(
        run_id=sample_metrics[0].run_id,
        session=sample_metrics[0].session,
        run=sample_metrics[0].run,
        filename="sub-01_<bad>.nii.gz",
        delta_te_s=sample_metrics[0].delta_te_s,
        mag_corr=-0.15,
        mag_z=sample_metrics[0].mag_z,
        phase_rmse_rad=sample_metrics[0].phase_rmse_rad,
        phase_z=sample_metrics[0].phase_z,
        global_phase_offset_rad=sample_metrics[0].global_phase_offset_rad,
        fov_overlap=sample_metrics[0].fov_overlap,
        status="outlier",
        reason='<script>alert("xss")</script>',
    )

    qc_dir = tmp_path / "qc"
    fig_path, montage_path = generate_qc_figures(
        qc_dir,
        "sub-01",
        "ses-custom",
        avg,
        brain_mask,
        injected_metrics,
        cache,
        offsets,
        3.5,
        3.5,
        0.70,
        0.80,
    )
    bids_filter_path = qc_dir / "sub-01_ses-custom_bids_filter.json"
    bids_filter_path.write_text("{}\n")

    config = PipelineConfig(
        bids_dir=tmp_path / "bids",
        participant_label="sub-01",
        output_dir=tmp_path / "out_dry_overlay",
        session_label="ses-custom",
        dry_run=True,
    )
    report_path = qc_dir / "sub-01_ses-custom_report.html"
    generate_html_report(
        report_path=report_path,
        subject="sub-01",
        session_label="ses-custom",
        config=config,
        discovery=discovery,
        avg=avg,
        target_shape=(24, 24, 16),
        target_voxel_sizes=(1.0, 1.0, 1.0),
        native_shape=(24, 24, 16),
        native_voxel_sizes=(2.0, 2.0, 3.0),
        metrics=injected_metrics,
        qc_figure_path=fig_path,
        montage_figure_path=montage_path,
        bids_filter_path=bids_filter_path,
        sdcflows_verified=None,
    )

    html = report_path.read_text(encoding="utf-8")
    assert "DRY RUN" in html
    assert "was written" not in html
    assert "without <code>--dry-run</code>" in html
    assert "sparse overlay" in html
    assert "magnitude2 missing in 1/2 inlier run(s)" in html
    assert '<script>alert("xss")</script>' not in html
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html
    assert "sub-01_&lt;bad&gt;.nii.gz" in html


def test_qc_figures_single_run_edge_case(tmp_path: Path) -> None:
    discovery, avg, brain_mask, sample_metrics, cache, offsets = _make_synthetic_qc_inputs(
        tmp_path,
        include_excluded_run=False,
    )
    single_metric = [sample_metrics[0]]
    qc_dir = tmp_path / "qc_single"
    tsv_path = write_qc_metrics_tsv(qc_dir, "sub-01", "ses-meanfmap", single_metric)
    assert tsv_path.name == "sub-01_ses-meanfmap_desc-qc_metrics.tsv"

    fig_path, montage_path = generate_qc_figures(
        qc_dir,
        "sub-01",
        "ses-meanfmap",
        avg,
        brain_mask,
        single_metric,
        cache,
        {single_metric[0].run_id: offsets[single_metric[0].run_id]},
        3.5,
        3.5,
        0.70,
        0.80,
    )
    assert fig_path.exists() and fig_path.stat().st_size > 1000
    assert montage_path.exists() and montage_path.stat().st_size > 1000
    assert len(plt.get_fignums()) == 0


def test_diagnostic_panel_n20_adjacent_outliers_near_top_no_overlap_and_spaced_ticks(
    tmp_path: Path,
) -> None:
    n_runs = 20
    outlier_indices = {0, 1, 9, 10, 18, 19}
    metrics = [
        RunMetrics(
            run_id=f"ses-{idx + 1:02d}_run-01",
            session=f"{idx + 1:02d}",
            run="01",
            filename=f"sub-01_ses-{idx + 1:02d}_run-01_phasediff.nii.gz",
            delta_te_s=0.00102,
            mag_corr=0.99 if idx not in outlier_indices else (0.995 - 0.002 * (idx % 2)),
            mag_z=0.0 if idx not in outlier_indices else -4.0,
            phase_rmse_rad=0.03 if idx not in outlier_indices else (0.09 + 0.001 * (idx % 2)),
            phase_z=0.0 if idx not in outlier_indices else 5.0,
            global_phase_offset_rad=0.0,
            fov_overlap=1.0 if idx not in outlier_indices else 0.998,
            status="outlier" if idx in outlier_indices else "included",
            reason="phase_z=5.00>3.50" if idx in outlier_indices else "",
        )
        for idx in range(n_runs)
    ]

    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=150, layout="constrained")
    try:
        _plot_diagnostic_panel(
            ax,
            metrics,
            [m.fov_overlap for m in metrics],
            ylabel="Fraction",
            title="Brain Mask FOV Overlap",
            thresholds=[(0.80, "#dc2626", "min = 0.80")],
            ylim=(0.0, 1.08),
        )
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        ticks = ax.get_xticks()
        assert len(ticks) >= 5
        assert np.all(np.diff(ticks) >= 2), f"Adjacent ticks collided: {ticks}"

        annotations = list(ax.texts)
        assert len(annotations) == len(outlier_indices)
        title_bbox = ax.title.get_window_extent(renderer=renderer)
        ax_bbox = ax.get_window_extent(renderer=renderer)
        ann_bboxes = []
        for ann in annotations:
            assert ann.get_verticalalignment() == "top"
            assert ann.xyann[1] <= -10.0
            bbox = Text.get_window_extent(ann, renderer=renderer)
            assert bbox.y1 < ax_bbox.y1
            assert not bbox.overlaps(title_bbox)
            ann_bboxes.append(bbox)

        for i in range(len(ann_bboxes)):
            for j in range(i + 1, len(ann_bboxes)):
                assert not ann_bboxes[i].overlaps(ann_bboxes[j]), (
                    f"Outlier labels {i} and {j} overlap: {ann_bboxes[i]} vs {ann_bboxes[j]}"
                )
    finally:
        plt.close(fig)

    # Also verify full generate_qc_figures renders cleanly with 20 runs & adjacent top outliers.
    _, avg, brain_mask, _, cache, _ = _make_synthetic_qc_inputs(tmp_path, include_excluded_run=False)
    qc_dir = tmp_path / "qc_n20"
    cached_ids = cache.run_ids
    full_metrics = [
        RunMetrics(
            run_id=cached_ids[idx % len(cached_ids)],
            session=f"{idx + 1:02d}",
            run="01",
            filename=f"sub-01_ses-{idx + 1:02d}_run-01_phasediff.nii.gz",
            delta_te_s=0.00102,
            mag_corr=m.mag_corr,
            mag_z=m.mag_z,
            phase_rmse_rad=m.phase_rmse_rad,
            phase_z=m.phase_z,
            global_phase_offset_rad=0.0,
            fov_overlap=m.fov_overlap,
            status=m.status,
            reason=m.reason,
        )
        for idx, m in enumerate(metrics)
    ]
    fig_path, montage_path = generate_qc_figures(
        qc_dir,
        "01",
        "meanfmap",
        avg,
        brain_mask,
        full_metrics,
        cache,
        {rid: 0.0 for rid in cached_ids},
        3.5,
        3.5,
        0.70,
        0.80,
    )
    assert fig_path.exists() and fig_path.stat().st_size > 1000
    assert montage_path.exists() and montage_path.stat().st_size > 1000
    assert len(plt.get_fignums()) == 0

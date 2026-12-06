# Python API & Architecture Reference

This document describes the package architecture, public Python API, and extension points for developers integrating or extending `meanfieldmap`.

---

## Architecture Overview

```text
cli.py ──▶ pipeline.py (run_pipeline)
              │
              ├──▶ discovery.py     (BIDSLayout query, entity pairing, ΔTE check, BOLD IntendedFor)
              ├──▶ phase.py         (au2rads decoding, [0, 2π) encoding, Otsu mask, gain normalization)
              ├──▶ registration.py  (N4 working copy, medoid, 2-pass SE(3) rigid template, --reference)
              ├──▶ averaging.py     (disk-backed complex resampling, 2-pass LOO phase offsets, averaging)
              ├──▶ outliers.py      (2-pass LOO MAD modified z-score dual-criterion filtering)
              ├──▶ bids_io.py       (BIDS session writer, bids_filter.json, sdcflows verification)
              └──▶ qc.py            (metrics TSV, matplotlib diagnostic/montage PNGs, HTML report)
```

All shared typed structures live in `src/meanfieldmap/models.py`.

---

## Programmatic Usage

> **Important (ITK threads):** If you set `PipelineConfig(threads=N)`, `run_pipeline` sets `os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"]` before lazily importing `ants`/`registration`. Ensure your own script has not already imported `ants` beforehand if you need `--threads` to take effect.

```python
from pathlib import Path
from meanfieldmap.models import PipelineConfig
from meanfieldmap.pipeline import run_pipeline

config = PipelineConfig(
    bids_dir=Path("/path/to/BIDS"),
    participant_label="07",           # "sub-07" is also accepted and normalized to "07"
    output_dir=Path("/path/to/overlay"),
    session_label="meanfmap",         # "ses-meanfmap" is also accepted
    voxel_size=1.0,
    phase_z_thresh=3.5,
    mag_z_thresh=3.5,
    min_mag_corr=0.70,
    min_fov_overlap=0.80,
    min_coverage_fraction=0.0,
    threads=4,
    overwrite=True,
    dry_run=False,
)

result = run_pipeline(config)
print("BIDS outputs:", result.output_files)
print("HTML report:", result.qc_files["html_report"])
print("sdcflows verified:", result.sdcflows_verified)
for m in result.metrics:
    print(f"{m.run_id}: status={m.status}, mag_corr={m.mag_corr:.3f}, phase_rmse={m.phase_rmse_rad:.4f} rad")
```

To align directly to a reference NIfTI image, pass `reference=Path(...)` and `voxel_size=None`:

```python
config = PipelineConfig(
    bids_dir=Path("/path/to/BIDS"),
    participant_label="07",
    output_dir=Path("/path/to/overlay"),
    voxel_size=None,
    reference=Path("/path/to/BIDS/sub-07/ses-01/func/sub-07_ses-01_task-rest_bold.nii.gz"),
)
```

---

## Module Reference

### `meanfieldmap.models`

- `normalize_entity_label(label: str, prefix: str) -> str` — Strips an optional `f"{prefix}-"` prefix and validates non-emptiness.
- `FieldmapRun` *(frozen dataclass)* — One discovered `phasediff` run, its sibling `magnitude1` / optional `magnitude2` paths, echo times (`echo_time1`, `echo_time2`, `delta_te`), and loaded JSON metadata dicts.
- `DiscoveryResult` — Subject label, candidate `runs`, manually `excluded_runs`, sorted `intended_for` BOLD paths, shared echo times, and `skipped_non_phasediff` paths.
- `RunMetrics` *(frozen dataclass)* — Per-run QC metrics (`mag_corr`, `mag_z`, `phase_rmse_rad`, `phase_z`, `global_phase_offset_rad`, `fov_overlap`), `status` (`"included" | "outlier" | "excluded"`), and `reason`.
- `PipelineConfig` — Full validated configuration mirroring CLI options (fail-fast `math.isfinite` and range validation in `__post_init__`).
- `PipelineResult` — Holds `config`, `discovery`, `metrics`, `output_files`, `qc_files`, and `sdcflows_verified`.

### `meanfieldmap.discovery`

- `discover_subject_data(bids_dir: Path, participant_label: str, session_label: str = "meanfmap", sessions: list[str] | None = None, exclude: list[str] | None = None, delta_te_tol: float = 1e-5, min_runs: int = 2) -> DiscoveryResult`
  - Builds a subject-scoped `pybids` `BIDSLayout` (ignoring sibling `sub-*` via anchored regexes while preserving `DEFAULT_LOCATIONS_TO_IGNORE`).
  - Excludes `session_label` from inputs and `IntendedFor` targets.
  - Pairs each `phasediff` with sibling `magnitude1` (required) and `magnitude2` (optional) by BIDS entities in the same `fmap/` directory.
  - Validates $\Delta\text{TE}$ consistency within `delta_te_tol` and collects magnitude `*_bold.nii.gz` paths (excluding `part-phase` and `sbref`).

### `meanfieldmap.phase`

- `phasediff_to_radians(path: Path) -> tuple[np.ndarray, nib.Nifti1Image]` — Converts Siemens-scaled/signed, float-radian, or arbitrary-unit (`sdcflows.utils.phasemanip.au2rads`) `phasediff` NIfTIs to `float32` radians in $[-\pi, \pi)$.
- `radians_to_phasediff_image(radians: np.ndarray, affine: np.ndarray, valid_mask: np.ndarray | None = None) -> nib.Nifti1Image` — Encodes wrapped phase into `[0, 2π)` `float32` NIfTI with `0.0` outside `valid_mask` and `qform`/`sform` code `1`.
- `compute_foreground_mask(mag: np.ndarray) -> np.ndarray` — 256-bin 1D Otsu threshold on positive voxels + largest connected component + 3D hole fill.
- `normalize_magnitudes(mag1_list: list[np.ndarray], mag2_list: list[np.ndarray | None] | None = None) -> tuple[list[np.ndarray], list[np.ndarray | None], list[float], float]` — Equalizes `magnitude1` foreground medians across runs and scales `magnitude2` by the matching `magnitude1` gain factor.

### `meanfieldmap.registration`

- `TemplateRegistrationResult` — Dataclass containing `target_grid_path`, `target_affine`, `target_shape`, `transforms` (`dict[run_id, list[transform_path]]`), `mean_mag1_template`, and consensus `brain_mask`.
- `n4_correct_magnitude(mag_nii: nib.Nifti1Image) -> ants.ANTsImage` — N4 bias-corrected ANTs working copy for registration.
- `select_medoid_index(mag_images: list[nib.Nifti1Image]) -> int` — Selects the run whose physical RAS foreground center-of-mass is closest to the group median.
- `build_oversampled_grid(ref_affine: np.ndarray, aligned_bounds_mm: tuple[np.ndarray, np.ndarray], voxel_size: float, pad_voxels: int = 2) -> tuple[np.ndarray, tuple[int, int, int]]` — Constructs an isotropic padded target grid preserving orientation and handedness.
- `build_unbiased_template_and_register(run_ids: list[str], mag1_images: list[nib.Nifti1Image], work_dir: Path, voxel_size: float | None = 1.0, reference_path: Path | None = None, random_seed: int = 42) -> TemplateRegistrationResult` — Runs 2-pass rigid template construction with SE(3) pose recentering and optional single-shot `--reference` alignment.
- `resample_nifti_to_grid(img: nib.Nifti1Image, target_grid_path: Path, transformlist: list[str], interpolator: str = "linear") -> np.ndarray` — Resamples a signed NIfTI array onto `target_grid_path` via `ants.apply_transforms`.

### `meanfieldmap.averaging`

- `ResampledRunCache` — Disk-backed `.npz` cache under `work_dir / "resampled"` streaming per-run `float32` `mag1`, optional `mag2`, `real`, `imag`, and `valid_fov` arrays to bound memory on large multi-session cohorts.
- `ResampledRunData` / `AveragingResult` — Typed containers for single-run cached arrays and final averaged volumes (`mean_mag1`, `mean_mag2`, `mean_phase_rad`, `coverage_weight`, `valid_mask`, `mag2_omitted_reason`).
- `resample_runs_complex(runs, norm_mag1, norm_mag2, phase_rad, target_grid_path, transforms, work_dir) -> ResampledRunCache`
- `align_global_phase_offsets(cache, brain_mask, active_ids=None) -> dict[str, float]`
- `compute_final_averages(cache, inlier_ids, phase_offsets, min_coverage_fraction=0.0, brain_mask=None) -> AveragingResult`

### `meanfieldmap.outliers`

- `detect_outliers(runs, cache, brain_mask, phase_z_thresh=3.5, mag_z_thresh=3.5, min_mag_corr=0.7, min_fov_overlap=0.8, disable_filter=False, min_inliers=2) -> tuple[list[RunMetrics], dict[str, float]]`

### `meanfieldmap.bids_io`

- `write_bids_session(output_dir, subject, session_label, avg, target_affine, discovery, overwrite=False, inlier_runs=None) -> dict[str, Path]`
- `write_bids_filter(qc_dir, subject, session_label) -> Path`
- `write_derivatives_description(derivatives_root) -> Path`
- `verify_with_sdcflows(bids_dir, output_dir, subject, session_label, bids_filter_path, expected_intended_for) -> bool`

### `meanfieldmap.qc`

- `write_qc_metrics_tsv(qc_dir, subject, session_label, metrics) -> Path`
- `generate_qc_figures(qc_dir, subject, session_label, avg, brain_mask, metrics, cache, phase_offsets, phase_z_thresh, mag_z_thresh, min_mag_corr, min_fov_overlap) -> tuple[Path, Path]`
- `generate_html_report(report_path, subject, session_label, config, discovery, avg, target_shape, target_voxel_sizes, native_shape, native_voxel_sizes, metrics, qc_figure_path, montage_figure_path, bids_filter_path, sdcflows_verified) -> Path`

### `meanfieldmap.pipeline` & `meanfieldmap.cli`

- `run_pipeline(config: PipelineConfig) -> PipelineResult`
- `build_parser() -> argparse.ArgumentParser`
- `main(argv: Sequence[str] | None = None) -> int`

---

## Testing & Extending to Other BIDS Fieldmap Types

Run the test suite with:

```bash
uv run pytest -v
```

### Extending Beyond `phasediff` (Future Versions)

The pipeline is structured so that adding new BIDS fieldmap modalities requires minimal changes to registration, outlier detection, and QC:
- **Two-phase maps (`phase1` + `phase2` + `magnitude1` + `magnitude2`):** Extend `discovery.py` to pair `phase1`/`phase2`, compute $\Delta\phi = \operatorname{angle}(e^{i(\phi_2 - \phi_1)})$ in `phase.py`, and feed directly into the existing complex-domain registration, averaging, and outlier pipeline.
- **Direct $B_0$ maps (`*_fieldmap.nii.gz` in Hz + `*_magnitude.nii.gz`) or PEPOLAR `epi` pairs:** Because these represent unwrapped scalar fields in Hz (or require per-session B0 estimation via `topup`/SDCFlows), add a scalar-Hz averaging path alongside `averaging.py` and emit BIDS Case 3 `*_fieldmap.{nii.gz,json}` (`Units: "Hz"`) + `*_magnitude.{nii.gz,json}` in `bids_io.py`.

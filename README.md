# meanfieldmap

Single-subject, multi-session BIDS CLI tool that rigidly aligns GRE `phasediff` + `magnitude` fieldmaps across sessions into an unbiased oversampled common space, detects and filters outlier runs, averages in the complex phase domain, and writes an fMRIPrep-ready `ses-meanfmap` session alongside a companion `--bids-filter-file` and self-contained HTML QC report.

## Installation

Requires Python 3.11 or 3.12 (for `antspyx` and `sdcflows` wheels), managed with [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
```

For development and running tests:

```bash
uv sync --dev
```

## Quickstart

Write the averaged `ses-meanfmap` session into a sparse BIDS overlay directory (leaving the input BIDS dataset untouched):

```bash
uv run meanfieldmap /path/to/BIDS \
  --participant-label 07 \
  --output-dir /path/to/meanfieldmap_overlay \
  --voxel-size 1.0
```

Or write directly into the BIDS root:

```bash
uv run meanfieldmap /path/to/BIDS --participant-label sub-07 --voxel-size 1.0
```

Align directly to a specific 3D or 4D reference NIfTI grid (e.g., an EPI BOLD run):

```bash
uv run meanfieldmap /path/to/BIDS \
  --participant-label 07 \
  --output-dir /path/to/meanfieldmap_overlay \
  --reference /path/to/BIDS/sub-07/ses-01/func/sub-07_ses-01_task-rest_bold.nii.gz
```

Preview outlier QC metrics and the HTML report without writing a BIDS session (`--dry-run`):

```bash
uv run meanfieldmap /path/to/BIDS \
  --participant-label 07 \
  --output-dir /path/to/meanfieldmap_overlay \
  --dry-run
```

## Outputs

- **BIDS fieldmap session** (skipped under `--dry-run`):
  - `<output-dir>/sub-<id>/ses-<session_label>/fmap/sub-<id>_ses-<session_label>_phasediff.{nii.gz,json}`
  - `<output-dir>/sub-<id>/ses-<session_label>/fmap/sub-<id>_ses-<session_label>_magnitude1.{nii.gz,json}`
  - `<output-dir>/sub-<id>/ses-<session_label>/fmap/sub-<id>_ses-<session_label>_magnitude2.{nii.gz,json}` (when consistently present across surviving inliers)
- **Derivatives & QC**:
  - `<output-dir>/derivatives/meanfieldmap/dataset_description.json`
  - `<output-dir>/derivatives/meanfieldmap/sub-<id>_ses-<session_label>_report.html` (self-contained HTML QC report)
  - `<output-dir>/derivatives/meanfieldmap/sub-<id>/sub-<id>_ses-<session_label>_bids_filter.json`
  - `<output-dir>/derivatives/meanfieldmap/sub-<id>/sub-<id>_ses-<session_label>_desc-qc_metrics.tsv`
  - `<output-dir>/derivatives/meanfieldmap/sub-<id>/sub-<id>_ses-<session_label>_desc-qc_report.png`
  - `<output-dir>/derivatives/meanfieldmap/sub-<id>/sub-<id>_ses-<session_label>_desc-qc_montage.png`

## Using with fMRIPrep

If you wrote into a sparse overlay `--output-dir`, merge or symlink `sub-<id>/ses-<session_label>` into your BIDS root (or a working BIDS copy), then pass the generated `bids_filter.json` to fMRIPrep so `sdcflows` uses only the averaged fieldmap session:

```bash
fmriprep /path/to/BIDS /path/to/fmriprep_out participant \
  --participant-label 07 \
  --bids-filter-file /path/to/output/derivatives/meanfieldmap/sub-07/sub-07_ses-meanfmap_bids_filter.json
```

If the input dataset already has `sub-<id>_sessions.tsv`, `meanfieldmap` leaves it untouched; add a `ses-<session_label>` row if running strict BIDS validation.

Note on `sdcflows 2.17.1`: `find_estimators` pops `session` out of `--bids-filter-file` before matching `B0FieldIdentifier` metadata. If any raw input session in `bids_dir` already defines `B0FieldIdentifier`, `sdcflows` will discover those `B0FieldIdentifier` estimators across sessions rather than the `IntendedFor`-only `ses-<session_label>` fieldmap; remove or strip `B0FieldIdentifier` from the working BIDS copy if you want `sdcflows` to use only the averaged `IntendedFor` fieldmap.

## Key Options

- `-p, --participant-label ID`: Subject ID (with or without `sub-`).
- `-o, --output-dir DIR`: Output root (defaults to `bids_dir`).
- `--qc-dir DIR`: Directory for `bids_filter.json`, QC TSV, QC PNGs, and HTML report (defaults to `<output-dir>/derivatives/meanfieldmap/sub-<id>`, with the HTML report at `<output-dir>/derivatives/meanfieldmap/`).
- `--session-label LABEL`: Output session label (default: `meanfmap`).
- `--voxel-size MM` / `--reference NII`: Target isotropic voxel size (default: `1.0` mm) or reference image grid (mutually exclusive).
- `--sessions SES [...]`: Optional subset of input sessions to include.
- `--exclude SUBSTR`: Repeatable run identifier or filename substring to exclude manually.
- `--phase-z-thresh`, `--mag-z-thresh`, `--min-mag-corr`, `--min-fov-overlap`, `--no-outlier-filter`, `--min-inliers`: Outlier QC controls.
- `--min-coverage-fraction`: Minimum inlier FOV coverage fraction per voxel (default `0.0` = union FOV).
- `--threads N`: Set `ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS`.
- `--overwrite` / `--dry-run`: Overwrite control and QC-only preview mode.

## Testing

```bash
uv run pytest -v
```

## Documentation

| Guide | Description |
|---|---|
| [User Guide & CLI Reference](docs/usage.md) | Complete CLI flag reference, workflows (sparse overlay, in-place, `--reference`, `--dry-run`, `--exclude`), fMRIPrep usage, and troubleshooting. |
| [Methods & MRI Physics](docs/methods.md) | Complex-domain averaging, `au2rads` compatibility & zero-centering, N4-conditioned SE(3) unbiased rigid template construction, and 2-pass LOO MAD outlier rejection. |
| [QC Report & Metrics Guide](docs/qc-guide.md) | Interpreting `desc-qc_metrics.tsv`, diagnostic plots, aligned montage panels, coverage maps, and threshold tuning. |
| [Python API & Architecture](docs/api.md) | Programmatic usage (`PipelineConfig`, `run_pipeline`), module reference, and extending to other BIDS fieldmap modalities. |

# User Guide & CLI Reference

This guide covers installing `meanfieldmap`, running common multi-session BIDS workflows, integrating the averaged fieldmap with fMRIPrep, and troubleshooting common dataset issues.

---

## Requirements & Installation

- **Python:** `3.11` or `3.12` (`requires-python = ">=3.11,<3.13"` for prebuilt `antspyx` and `sdcflows` binary wheels on macOS Apple Silicon / Intel and Linux).
- **Package manager:** [`uv`](https://docs.astral.sh/uv/) (automatically provisions Python 3.12 even if your system `python3` is newer, such as 3.14).
- **External binaries:** None required. `meanfieldmap` runs natively in pure Python (`antspyx`, `sdcflows`, `pybids`, `nibabel`, `numpy`, `scipy`, `matplotlib`) without FSL, ANTs CLI, or Docker.

```bash
# Install runtime environment
uv sync

# Install runtime + test dependencies (pytest)
uv sync --dev

# Verify CLI installation
uv run meanfieldmap --help
uv run meanfieldmap --version
```

---

## Input BIDS Dataset Expectations

In v1, `meanfieldmap` averages **BIDS GRE phase-difference (`phasediff`) fieldmaps** for a single subject across multiple sessions:

- Each candidate fieldmap consists of:
  - `*_phasediff.nii.gz` + `*_phasediff.json` (must contain finite positive `EchoTime1` and `EchoTime2` with `EchoTime2 > EchoTime1`)
  - Matching `*_magnitude1.nii.gz` + `*_magnitude1.json` in the same `fmap/` directory (required)
  - Matching `*_magnitude2.nii.gz` + `*_magnitude2.json` (optional; averaged and written if present for **all** surviving inlier runs)
- **All available `phasediff` runs are discovered**, including runs that do not yet carry `IntendedFor` or `B0FieldIdentifier` metadata.
- **Echo-time consistency:** All candidate runs must share the same $\Delta\text{TE} = \text{EchoTime2} - \text{EchoTime1}$ within `1e-5 s` (`0.01 ms`). If multiple $\Delta\text{TE}$ groups exist, `meanfieldmap` exits with an error listing every `(EchoTime1, EchoTime2, delta_te)` group so you can select a homogeneous subset with `--sessions` or `--exclude`.
- **Non-`phasediff` fieldmaps** (e.g., PEPOLAR `*_epi.nii.gz`, `*_phase1`/`*_phase2`, or direct `*_fieldmap.nii.gz`) are skipped with a warning in v1.
- **Target `IntendedFor` scans:** All magnitude `*_bold.nii.gz` runs across the subject's sessions (excluding `--session-label`, excluding `part-phase` BOLD files, and excluding `*_sbref.nii.gz`, since fMRIPrep automatically pairs matching `sbref` images with their `bold` runs).
- **Idempotency:** The output session (`--session-label`, default `meanfmap`) is always excluded from both fieldmap discovery and target BOLD discovery, so re-running with `--overwrite` never averages a previous mean fieldmap back into itself.

---

## Complete CLI Reference

```text
meanfieldmap BIDS_DIR --participant-label ID [OPTIONS]
```

### Required Arguments

| Argument | Description |
|---|---|
| `BIDS_DIR` | Positional path to the input BIDS dataset root. |
| `-p, --participant-label ID` | Subject identifier, with or without the `sub-` prefix (e.g. `07` or `sub-07` both normalize to `07`). |

### Output & Session Options

| Option | Default | Valid Range / Behavior |
|---|---|---|
| `-o, --output-dir DIR` | `BIDS_DIR` | BIDS root where `sub-<id>/ses-<session_label>/fmap/` is written. When different from `BIDS_DIR`, writes a **sparse BIDS overlay** (no root `dataset_description.json`, no copied existing sessions). |
| `--qc-dir DIR` | `<output-dir>/derivatives/meanfieldmap/sub-<id>` | Directory for `bids_filter.json`, QC metrics TSV, and QC PNG figures. When omitted, the HTML report is placed at `<output-dir>/derivatives/meanfieldmap/sub-<id>_ses-<session_label>_report.html` and `dataset_description.json` is written at `<output-dir>/derivatives/meanfieldmap/`. When explicitly set, the HTML report is written inside `--qc-dir`. |
| `--session-label LABEL` | `meanfmap` | Output BIDS session label, with or without `ses-` prefix (creates `ses-<label>`). |
| `--overwrite` | `False` | Allow replacing an existing `sub-<id>/ses-<session_label>/fmap/` directory. Cleans the directory before writing so no stale files (such as an older `magnitude2`) remain. |
| `--dry-run` | `False` | Run full discovery, registration, resampling, outlier detection, and QC/HTML generation without writing `sub-<id>/ses-<session_label>/`. |

### Target Grid & Oversampling Options

`--voxel-size` and `--reference` are **mutually exclusive**.

| Option | Default | Valid Range / Behavior |
|---|---|---|
| `--voxel-size MM` | `1.0` | Finite float `> 0`. Target isotropic voxel spacing (in mm) for the unbiased rigid-body group template grid. |
| `--reference NII` | `None` | Path to a 3D or 4D NIfTI image defining both the exact target voxel grid/affine and final anatomical pose (4D images are collapsed to their 3D temporal mean for rigid registration). |
| `--min-coverage-fraction C` | `0.0` | Finite float in `[0.0, 1.0]`. Per-voxel valid FOV support threshold $W(x) \ge \max(0.5,\; C \cdot N_{\text{inliers}})$. Default `0.0` preserves the union FOV ($W \ge 0.5$); setting `0.5` requires majority-session coverage. |

### Run Selection & Outlier Filtering Options

| Option | Default | Valid Range / Behavior |
|---|---|---|
| `--sessions SES [...]` | `None` | Space- or comma-separated list of input session labels to include (with or without `ses-` prefix). |
| `--exclude SUBSTR` | `None` | Repeatable option. Excludes any candidate run whose `run_id` or `phasediff` filename contains `SUBSTR` (case-sensitive substring match). Excluded runs still appear in the QC TSV and HTML report with `status=excluded`. |
| `--phase-z-thresh Z` | `3.5` | Finite float `> 0`. One-sided modified z-score threshold for flagging high circular phase RMSE (`phase_z > Z`). |
| `--mag-z-thresh Z` | `3.5` | Finite float `> 0`. One-sided modified z-score threshold for flagging low `magnitude1` correlation (`mag_z < -Z`). |
| `--min-mag-corr R` | `0.70` | Finite float in `[-1.0, 1.0]`. Absolute minimum `magnitude1` Pearson correlation floor against the leave-one-out consensus. |
| `--min-fov-overlap F` | `0.80` | Finite float in `[0.0, 1.0]`. Minimum fraction of consensus brain mask voxels covered by a run's valid slab FOV. |
| `--no-outlier-filter` | `False` | Compute and report all QC metrics without rejecting any runs. |
| `--min-inliers N` | `2` | Integer `>= 1`. Minimum number of surviving inliers required; aborts with an error if fewer survive. |

### Execution & Misc Options

| Option | Default | Description |
|---|---|---|
| `--threads N` | `None` | Integer `>= 1`. Sets `ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=N` before ANTs/ITK initializes. Use `--threads 1` for maximum run-to-run determinism. |
| `--version` | — | Print `meanfieldmap <version>` and exit. |

### Exit Codes

- `0`: Pipeline completed successfully (including `sdcflows` verification when not in `--dry-run`).
- `1`: Validation, I/O, discovery, outlier-count, or verification error (error message logged cleanly to stderr).
- `2`: Invalid CLI syntax or mutually exclusive flags (`argparse`).

---

## Common Workflows

### 1. Safe First Pass: Sparse Overlay or `--dry-run`

Preview registration and outlier diagnostics on a multi-session subject without modifying the input BIDS tree:

```bash
uv run meanfieldmap /Volumes/extdata1/NSD/BIDS \
  --participant-label 07 \
  --output-dir /tmp/nsd_sub07_meanfmap \
  --voxel-size 1.0 \
  --dry-run
```

Open `/tmp/nsd_sub07_meanfmap/derivatives/meanfieldmap/sub-07_ses-meanfmap_report.html` in a browser to inspect the outlier scatter plots, metrics table, and per-run axial montage.

### 2. Write Directly into a BIDS Dataset (Non-Destructive)

Once satisfied with the thresholds (or any manual `--exclude` flags), write `ses-meanfmap` directly into the BIDS root—existing sessions and JSON sidecars remain untouched:

```bash
uv run meanfieldmap /path/to/BIDS \
  --participant-label 07 \
  --voxel-size 1.0 \
  --threads 4
```

### 3. Manual Override After Inspecting QC

If the QC montage reveals a subtle artifactual run that stayed just inside automatic z-score thresholds, exclude it explicitly and re-run with `--overwrite`:

```bash
uv run meanfieldmap /path/to/BIDS \
  --participant-label 07 \
  --exclude ses-nsd10_run-03 \
  --exclude ses-nsd14_run-02 \
  --overwrite
```

### 4. Aligning to an Anatomical or BOLD Reference Grid

To produce the mean fieldmap directly on a specific T1w or BOLD grid (for example, `1.8 mm` isotropic BOLD):

```bash
uv run meanfieldmap /path/to/BIDS \
  --participant-label 07 \
  --output-dir /path/to/overlay \
  --reference /path/to/BIDS/sub-07/ses-nsd10/func/sub-07_ses-nsd10_task-nsdcore_run-01_bold.nii.gz
```

`meanfieldmap` collapses the 4D BOLD reference to its 3D temporal mean, rigidly registers the unbiased mean `magnitude1` template to that reference, and resamples each native fieldmap in a single composed transform directly onto the reference grid.

### 5. Selecting Specific Sessions or Restricting Coverage

```bash
# Average only sessions nsd10 through nsd14 and require >= 50% inlier coverage per voxel
uv run meanfieldmap /path/to/BIDS \
  --participant-label 07 \
  --sessions nsd10 nsd11 nsd12 nsd13 nsd14 \
  --min-coverage-fraction 0.5 \
  --output-dir /path/to/overlay
```

---

## Using the Output with fMRIPrep

`meanfieldmap` writes a ready-to-use `bids_filter.json` in `derivatives/meanfieldmap/sub-<id>/`:

```json
{
  "fmap": {
    "datatype": "fmap",
    "session": "meanfmap"
  }
}
```

### In-place (`--output-dir` omitted)

Pass the generated filter file directly to fMRIPrep:

```bash
fmriprep /path/to/BIDS /path/to/fmriprep_out participant \
  --participant-label 07 \
  --bids-filter-file /path/to/BIDS/derivatives/meanfieldmap/sub-07/sub-07_ses-meanfmap_bids_filter.json
```

### Sparse overlay (`--output-dir` differs from `BIDS_DIR`)

Copy or symlink `<output-dir>/sub-<id>/ses-<session_label>` into your BIDS root (or a working BIDS copy), then invoke fMRIPrep with `--bids-filter-file` pointing to the generated `bids_filter.json`.

---

## Troubleshooting & Caveats

### Mixed $\Delta\text{TE}$ error
Complex-domain averaging combines wrapped phase angles directly and requires a common $\Delta\text{TE} = \text{EchoTime2} - \text{EchoTime1}$. If your subject has sessions acquired with two different echo-time spacings, the error message lists each distinct `(EchoTime1, EchoTime2, delta_te)` group and run count; use `--sessions` or `--exclude` to select one consistent protocol.

### Existing `sub-<id>_sessions.tsv`
To preserve strict non-destructive behavior, `meanfieldmap` never modifies an existing `sub-<id>_sessions.tsv` and logs a warning instead. If you run fMRIPrep with strict BIDS validation enabled on a dataset that contains `sessions.tsv`, add a `ses-<session_label>` row to your working copy (or pass `--skip_bids_validation` to fMRIPrep if appropriate).

### Datasets with pre-existing `B0FieldIdentifier` metadata (`sdcflows 2.17.1` caveat)
In `sdcflows 2.17.1`, `find_estimators` pops `"session"` out of `--bids-filter-file` before matching `B0FieldIdentifier` metadata. If raw input sessions already declare `B0FieldIdentifier`/`B0FieldSource`, fMRIPrep/SDCFlows will prefer those `B0FieldIdentifier` estimators across all sessions over the `IntendedFor`-only `ses-meanfmap`. Workaround: strip `B0FieldIdentifier`/`B0FieldSource` from a working copy of the BIDS JSON sidecars when running fMRIPrep with `ses-meanfmap`.

### Minor multi-threaded registration variance
Multi-threaded ITK/ANTs optimization can exhibit ~0.3–0.5° run-to-run sampling variation on borderline runs (occasionally flipping a borderline run near the z-score threshold). Pass `--threads 1` when exact bitwise reproducibility across repeated runs is needed.

### Post-write `sdcflows` verification fails
If `verify_with_sdcflows` raises an error, `meanfieldmap` still emits the HTML QC report (marked **Failed**) before exiting with code `1`, so you can inspect the exact run metadata and `IntendedFor` paths.

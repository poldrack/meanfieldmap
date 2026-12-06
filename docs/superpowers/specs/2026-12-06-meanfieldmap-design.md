# Design Specification: `meanfieldmap`

Date: 2026-12-06
Status: Approved

## 1. Intent & Why

In dense multi-session fMRI datasets—such as the 7T Natural Scenes Dataset (e.g., `/Volumes/extdata1/NSD/BIDS/sub-07`, which has 10 functional sessions, 120 `1.8 mm` isotropic BOLD runs, and 39 GRE `phasediff` + `magnitude1` + `magnitude2` fieldmap sets at `2.16 × 2.16 × 3.6 mm`)—individual session fieldmaps are noisy, thick-sliced along the through-plane axis, occasionally corrupted by motion or shim artifacts, and sometimes incomplete (for example, `ses-nsd18` has 3 fieldmaps for 12 BOLD runs, leaving 2 BOLD runs without an `IntendedFor` fieldmap).

`meanfieldmap` is a single-subject, multi-session BIDS CLI tool that:
1. Rigidly aligns all available fieldmaps for a subject across sessions into an unbiased, higher-resolution (oversampled) common space.
2. Detects and filters out outlier fieldmaps caused by artifacts, noise, shim failures, or misregistration.
3. Averages the remaining inlier fieldmaps in the complex (circular) phase domain to avoid phase-wrapping artifacts.
4. Writes a BIDS-valid mean fieldmap into a new session (default `ses-meanfmap`) plus a companion fMRIPrep `--bids-filter-file` and QC report, ready for downstream susceptibility distortion correction in fMRIPrep.

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **fMRIPrep-ready BIDS output**: Produce a BIDS-valid `sub-<id>/ses-<session_label>/fmap/` session containing `phasediff`, `magnitude1`, and (when consistently present) `magnitude2` NIfTIs and JSON sidecars with `IntendedFor` covering all subject BOLD runs.
- **Non-destructive workflow**: Never modify existing BIDS sessions or their JSON sidecars. Emit a companion `bids_filter.json` so fMRIPrep uses only `ses-<session_label>` for fieldmaps without colliding with existing per-session `IntendedFor` entries.
- **Wrap-free oversampled averaging**: Resample and average `phasediff` maps in the complex domain onto a higher-resolution isotropic grid (default `1.0 mm` isotropic, or a user-provided reference grid), eliminating $\pm\pi$ wrap interpolation artifacts and leveraging sub-voxel pose shifts across sessions.
- **Transparent outlier rejection**: Automatically detect and reject corrupted fieldmaps using robust dual-criterion metrics (wrap-free phase residual and magnitude similarity inside a consensus brain mask), with full per-run QC metrics, visual inspection figures, and manual override/dry-run support.
- **Pure-Python installation via `uv`**: Depend on `antspyx` and `sdcflows` (pure-Python discovery/phase-scaling layer only) so the tool runs natively on macOS (Apple Silicon / Intel) and Linux with zero FSL/ANTs CLI or Docker requirements.
- **Extensible structure**: Keep fieldmap discovery/loading separated from registration, averaging, outlier filtering, and output writing so additional BIDS fieldmap types (`phase1`/`phase2`, direct `fieldmap` in Hz, PEPOLAR `epi`) can be added later.

### Non-Goals (v1)
- Non-`phasediff` input fieldmap types (`epi`/PEPOLAR, `phase1`/`phase2`, direct `fieldmap` in Hz).
- Multi-subject orchestration inside the tool (invoked one subject at a time via `--participant-label`).
- Non-linear/deformable registration across sessions (6-DOF rigid body only; adult head geometry is rigid and deformable warps risk distorting physical $B_0$ geometry).
- Iterative PSF deconvolution / super-resolution reconstruction.
- Running fMRIPrep or performing EPI unwarping itself.

### Anti-Goals (Failure Modes to Prevent)
- **Naive scalar interpolation or averaging of wrapped `phasediff` values**, which creates catastrophic near-zero streaks along $\pm\pi$ wrap boundaries.
- **Polluting the raw BIDS tree with non-BIDS files** (`bids_filter.json`, QC PNGs/TSVs), which breaks fMRIPrep's built-in BIDS validation.
- **Silently averaging fieldmaps with incompatible $\Delta\text{TE}$** (`EchoTime2 - EchoTime1`), which mixes incomparable phase-per-Hz scales.
- **Self-ingestion on re-run**: re-running the tool on a dataset that already contains `ses-meanfmap` must never include `ses-meanfmap` as an input run.
- **Silent inclusion of corrupted or misregistered runs** without surfaced QC metrics and visualizations.

## 3. Approaches Considered

### Approach A: Complex-domain averaging in an unbiased magnitude template → BIDS `phasediff` + `magnitude` *(Selected)*
- Build an unbiased rigid-body group template from `magnitude1` images across sessions, define an oversampled target grid (default `1.0 mm` iso), convert each `phasediff` to radians via `sdcflows.utils.phasemanip.au2rads`, resample magnitude-weighted complex phasors onto the target grid, remove per-run global phase offsets, filter outliers using wrap-free circular phase residuals and magnitude correlation, average inliers in the complex domain, and write BIDS `phasediff` + `magnitude1`/`magnitude2` + `bids_filter.json`.
- **Why selected**: Completely avoids per-run 3D phase unwrapping—critical at 7T where noisy, thick-slice runs easily suffer branch-cut unwrapping errors. fMRIPrep's SDCFlows then unwraps a single high-SNR, oversampled mean fieldmap. Runs natively in pure Python (`antspyx` + `sdcflows`) with no FSL/Docker dependency.
- **Trade-off**: Requires all averaged runs to share the same $\Delta\text{TE}$ (verified explicitly before averaging).

### Approach B: Unwrap each run to $B_0$ (Hz) first → average in Hz → BIDS direct `fieldmap` (Hz) + `magnitude` *(Not selected for v1)*
- Brain-mask and 3D-unwrap every individual run to Hz before rigid alignment, outlier filtering, and averaging, outputting BIDS Case 3 `*_fieldmap.nii.gz` (`Units: "Hz"`).
- **Trade-off**: Supports mixed $\Delta\text{TE}$ and heterogeneous fieldmap types natively, but relies on accurate 3D unwrapping of every individual noisy 7T run (which risks branch-cut failures poisoning the average or triggering false outlier rejections) and requires external/containerized unwrappers such as FSL `prelude` or ROMEO.

### Approach C: Complex-domain averaging + iterative super-resolution reconstruction (SRR) *(Not selected)*
- Model the `3.6 mm` through-plane slice PSF and iteratively deconvolve shifted/rotated sessions onto the oversampled grid.
- **Trade-off**: Potentially sharper through-plane resolution when slice orientations vary widely, but high regularization sensitivity, slower runtime, and ringing risk near steep 7T air–tissue susceptibility gradients.

## 4. Decisions & Constraints

### User-Approved Decisions
- **Target use case**: Downstream fieldmap for fMRIPrep in a new BIDS session (default `ses-meanfmap`).
- **Initial fieldmap modality**: BIDS `phasediff` + `magnitude1` (+ `magnitude2` when present), modeled on `/Volumes/extdata1/NSD/BIDS/sub-07`.
- **Integration with existing fmaps**: Non-destructive—leave all existing session files/sidecars untouched and emit a companion fMRIPrep `--bids-filter-file` JSON restricting `fmap` queries to `ses-<session_label>`.
- **Core method**: Approach A (complex-domain averaging → BIDS `phasediff` + `magnitude`).
- **Core libraries**: `antspyx` for rigid registration/N4 bias correction and `sdcflows` for pure-Python BIDS fieldmap discovery and phase scaling (`find_estimators`, `au2rads`).

### Agent Design Calls (confirm during review)
- **Default oversampling resolution**: `1.0 mm` isotropic (`--voxel-size 1.0`), with optional `--reference <nii.gz>` to match a specific BOLD/T1w grid.
- **`--reference` alignment semantics**: When `--reference <nii.gz>` is provided, it serves as both the target voxel grid and final anatomical pose—the unbiased mean `magnitude1` template is rigidly registered to `--reference` (using the temporal mean volume if `--reference` is 4D) and that transform is composed with each run's $T_k$ so every run is resampled in a single shot directly into `--reference` space without clipping or pose mismatch.
- **Python packaging & version constraint**: Project managed with `uv`, `src/meanfieldmap/` package layout, `requires-python = ">=3.11,<3.13"` (targeting Python 3.12 so prebuilt `antspyx` and `sdcflows` wheels install cleanly on macOS arm64 and Linux; note that the host system `python3` is 3.14, so `uv` will provision a compatible Python).
- **Output directory separation & sparse overlay behavior**:
  - BIDS session files go to `<output_dir>/sub-<id>/ses-<session_label>/fmap/` (`--output-dir` defaults to `bids_dir`). When `--output-dir` differs from `bids_dir`, `<output_dir>` is written as a **sparse BIDS overlay** (no root `dataset_description.json` and no copied/symlinked existing sessions) so it can be merged cleanly into `bids_dir` without clobbering dataset metadata.
  - Non-BIDS files (`bids_filter.json`, QC metrics TSV, QC figures, and a self-contained HTML report) go to `<qc_dir>`, defaulting to `<output_dir>/derivatives/meanfieldmap/sub-<id>/`, with the top-level HTML report at `<output_dir>/derivatives/meanfieldmap/sub-<id>_ses-<session_label>_report.html` (or `<qc_dir>/sub-<id>_ses-<session_label>_report.html` if `--qc-dir` is explicitly overridden) alongside a BIDS-derivatives `dataset_description.json` in `<output_dir>/derivatives/meanfieldmap/`.
  - Post-write `sdcflows.utils.wrangler.find_estimators` verification runs directly on `bids_dir` when `output_dir == bids_dir`, or on an ephemeral temporary symlink overlay combining `bids_dir` + `<output_dir>/sub-<id>/ses-<session_label>` when `output_dir != bids_dir`.
- **`IntendedFor` target selection**: Populate `IntendedFor` with all magnitude `*_bold.nii.gz` runs across sessions (excluding `part-phase` BOLD files and excluding `*_sbref.nii.gz`, matching BIDS/fMRIPrep conventions where fMRIPrep automatically pairs `sbref` with its `bold` run, as well as NSD `sub-07`'s existing `IntendedFor` convention).
- **Shared final FOV support mask**: `magnitude1`, `magnitude2`, and `phasediff` all share the exact same valid-FOV support mask: $W(x) \ge \max(0.5,\, c \cdot N_{\text{inliers}})$ where $c$ is `--min-coverage-fraction` (default `0.0`, i.e., union FOV support `W(x) >= 0.5` so inferior/superior slices present in fewer than half of sessions are preserved rather than clipped, while empty/fringe voxels are zeroed consistently across magnitude and phase).
- **Overwrite & idempotency policy**: Refuse to overwrite an existing `sub-<id>/ses-<session_label>/` unless `--overwrite` is passed; always exclude `--session-label` when discovering input fieldmaps and target BOLDs.
- **Mixed $\Delta\text{TE}$ handling**: Fail with an informative error listing the distinct `(EchoTime1, EchoTime2, delta_te)` groups found across runs if $\Delta\text{TE}$ differs by more than `1e-5 s` (`0.01 ms`), rather than silently averaging incompatible phase maps. (Provide `--sessions` / `--exclude` so users can select a homogeneous subset.)

## 5. Pipeline Architecture & Algorithms

### 5.1 Discovery & Validation
1. Initialize a `bids.BIDSLayout` rooted at `bids_dir` (indexing the subject and excluding derivatives).
2. Query `BIDSLayout` directly for **all** `fmap` NIfTI files for `sub-<participant_label>` with `suffix="phasediff"` across all sessions (excluding `session == session_label` for idempotency). Querying `BIDSLayout` directly—rather than restricting input discovery to `find_estimators`—ensures that **all available `phasediff` fieldmaps** are included even if a run lacks `IntendedFor` or `B0FieldIdentifier` metadata. Also check for non-`phasediff` `fmap` files (`epi`, `phase1`, `fieldmap`) and log a clear warning if any are present and skipped in v1.
3. For each discovered `phasediff` file, resolve its matching `phasediff.json`, required `magnitude1` NIfTI/JSON, and optional `magnitude2` NIfTI/JSON by matching BIDS entities (`session`, `acq`, `run`, etc.) in the same `fmap/` directory. (Skip with a clear warning if a `phasediff` has no matching `magnitude1` or missing echo times.)
4. Apply optional `--sessions` inclusion filter and `--exclude` exclusion filter (matching session/run labels or basenames).
5. Validate $\Delta\text{TE} = \text{EchoTime2} - \text{EchoTime1}$ consistency across all candidate runs (tolerance `1e-5 s`) and require at least 2 candidate runs.
6. Discover all target magnitude BOLD NIfTI files (`datatype="func"`, `suffix="bold"`, excluding `part="phase"` and excluding `suffix="sbref"`) for `sub-<participant_label>` across all sessions (excluding `session_label`), formatted as BIDS subject-relative paths (e.g., `ses-nsd10/func/sub-07_ses-nsd10_task-nsdcore_run-01_bold.nii.gz`) sorted deterministically for `IntendedFor`.

### 5.2 Phase Scaling & Magnitude Normalization
- **Phase to radians**: Convert each `phasediff` image to radians $\phi_k$ using `sdcflows.utils.phasemanip.au2rads`.
- **Magnitude intensity normalization**: Within a quick per-run foreground mask (Otsu threshold on `magnitude1`), compute the median foreground intensity $m_k$ of `magnitude1` and scale `magnitude1` (and `magnitude2`, if present, using `magnitude1`'s scale factor to preserve the relative echo-decay ratio) by $\bar{m} / m_k$, where $\bar{m}$ is the median of $\{m_k\}$ across runs. This prevents session-to-session coil gain or `TxRefAmp` changes from biasing the average.
- **N4 bias-corrected working copy (registration only)**: Compute an N4 bias-corrected copy of each `magnitude1` via `ants.n4_bias_field_correction` (using the foreground mask) solely to drive rigid registration without 7T B1 receive-coil shading bias. Averaging uses the intensity-normalized, non-N4'd magnitudes.

### 5.3 Unbiased Rigid-Body Template & Oversampled Target Grid
1. **Initial reference selection**: Choose the medoid run (the run whose physical foreground center-of-mass is closest to the group median center-of-mass) rather than an arbitrary first run.
2. **Iterative unbiased rigid template (2 passes)**:
   - Pass 1: Rigidly register (`ants.registration(..., type_of_transform="Rigid")`) every N4-corrected `magnitude1` to the initial reference.
   - **Pose recentering (unbiasing)**: Average the 6-DOF rigid transforms in SE(3) (mean translation + mean rotation via Lie algebra / quaternion mean) and apply the inverse of that mean rigid transform to the reference grid so the template sits at the **mean head pose** across sessions.
   - Define the **oversampled template grid** (default mode, without `--reference`): construct an isotropic grid at `--voxel-size` (default `1.0 mm`) aligned to the recentered template orientation, spanning the bounding box of the aligned runs' union FOV (padded by 2 voxels so brain tissue is not clipped).
   - Resample all N4-corrected `magnitude1` images onto the oversampled template grid and compute the Pass-1 mean N4 magnitude template.
   - Pass 2: Rigidly register every native N4-corrected `magnitude1` directly to the Pass-1 oversampled mean template to obtain final per-run rigid transforms $T_k^{\text{tpl}}$.
   - **Optional `--reference <nii.gz>` alignment**: If `--reference` is provided, load the reference image (collapsing 4D images to a 3D temporal mean volume for registration), rigidly register the Pass-2 mean N4 `magnitude1` template to the 3D reference using Mattes Mutual Information (`T_tpl2ref`), set the final target grid to the exact 3D grid/affine of `--reference`, and compose `T_k = T_tpl2ref ∘ T_k^{tpl}` so each native run is resampled only once directly onto `--reference`. Otherwise, `T_k = T_k^{tpl}` and the target grid is the oversampled template grid.
3. **Consensus brain/foreground mask**: Compute a brain/foreground mask $B$ on the final target grid from the Pass-2 mean `magnitude1` (using `ants.get_mask` or Otsu + largest connected component + hole filling) for global phase alignment and outlier evaluation.

### 5.4 Wrap-Free Complex Resampling & Global Phase Offset Alignment
For each run $k$:
1. In native space, construct the **magnitude-weighted complex phasor**:
   $$R_k = M_k \cos(\phi_k), \qquad I_k = M_k \sin(\phi_k)$$
   where $M_k$ is the intensity-normalized `magnitude1` (clamped $\ge 0$). Weighting by $M_k$ before interpolation prevents random background air phase from bleeding into cortical edge voxels during resampling and yields SNR-optimal weighting during averaging.
2. Also construct a native valid-FOV indicator image $V_k \equiv 1$ inside the native volume.
3. Apply $T_k$ to resample $M_k$ (and `magnitude2` if present), $R_k$, $I_k$, and $V_k$ onto the oversampled target grid (linear interpolation for $V_k$ and complex components $R_k, I_k$ to avoid ringing near steep susceptibility gradients; linear or B-spline clamped $\ge 0$ for magnitudes).
4. **Global phase-offset alignment**:
   - Across sessions, global scanner center-frequency drift adds a spatially uniform phase offset $\theta_k$ that would cause destructive interference in complex averaging if unaligned.
   - Initialize a complex reference $C_{\text{ref}}$ from the run with highest magnitude correlation to the Pass-2 mean magnitude template.
   - For each run $k$, compute the circular global phase offset inside the valid consensus brain mask $B_k = B \cap (V_k > 0.99)$:
     $$\theta_k = \operatorname{atan2}\!\left(\sum_{x \in B_k} \operatorname{Im}\!\big(C_{\text{ref}}^*(x)\, \tilde{C}_k(x)\big),\; \sum_{x \in B_k} \operatorname{Re}\!\big(C_{\text{ref}}^*(x)\, \tilde{C}_k(x)\big)\right)$$
     where $\tilde{C}_k = \tilde{R}_k + i \tilde{I}_k$.
   - Rotate run $k$'s complex field by $e^{-i\theta_k}$: $\tilde{C}'_k = \tilde{C}_k e^{-i\theta_k}$.
   - Compute the initial complex sum $S = \sum_k \tilde{C}'_k$ and run one refinement pass recomputing $\theta_k$ against the leave-one-out consensus $S_{-k} = S - \tilde{C}'_k$ so the reference is unbiased by any single run.

### 5.5 Dual-Criterion Robust Outlier Detection
Evaluate three per-run quality metrics inside the valid consensus brain mask $B_k$:
1. **FOV overlap** (`fov_overlap`): fraction of consensus brain mask voxels where $V_k > 0.99$.
2. **Magnitude similarity** (`mag_corr`): Pearson correlation between resampled `magnitude1` $\tilde{M}_k$ and the leave-one-out mean `magnitude1` $\bar{M}_{-k}$ over $B_k$.
3. **Wrap-free circular phase residual** (`phase_rmse_rad`): magnitude-weighted circular RMS angular discrepancy (in radians) between $\arg(\tilde{C}'_k)$ and the leave-one-out consensus phase $\bar{\phi}_{-k} = \arg(S_{-k})$ over $B_k$:
   $$\text{phase\_rmse}_k = \sqrt{\frac{\sum_{x \in B_k} \tilde{M}_k(x)\, \left[\operatorname{angle}\!\left(e^{i(\arg(\tilde{C}'_k(x)) - \bar{\phi}_{-k}(x))}\right)\right]^2}{\sum_{x \in B_k} \tilde{M}_k(x)}}$$

**Rejection rule (robust modified z-score, 2-pass)**:
- Compute median and scaled MAD ($\text{MAD}_s = 1.4826 \cdot \operatorname{median}(|x - \operatorname{median}(x)|)$, with a small positive floor $\epsilon$ to prevent division by zero on near-identical runs).
- Flag a run as an outlier if any of:
  - `phase_z > --phase-z-thresh` (one-sided high residual; default `3.5`)
  - `mag_z < -(--mag-z-thresh)` (one-sided low similarity; default `3.5`) or `mag_corr < --min-mag-corr` (absolute safety floor; default `0.70`)
  - `fov_overlap < --min-fov-overlap` (default `0.80`)
- After Pass 1 flags any severe outliers, recompute the leave-one-out consensus on the surviving runs and re-evaluate metrics once (Pass 2) so a severe outlier cannot mask a secondary outlier (or unfairly skew a borderline run).
- If `--no-outlier-filter` is passed, compute and log all metrics in the QC report without rejecting runs.
- Require at least 2 surviving inliers (unless `--min-inliers 1` is explicitly set); otherwise abort with an actionable error pointing to the QC TSV.

### 5.6 Final Averaging, BIDS Writing & Verification
- **Final averages over inliers** (using streaming accumulation so peak RAM stays modest even for 40+ runs at `1.0 mm`):
  - Track valid coverage weight sum $W(x) = \sum_{k \in \text{inliers}} V_k(x)$.
  - Define a single shared valid support mask $M_{\text{valid}}(x) = \big(W(x) \ge \max(0.5,\; c \cdot N_{\text{inliers}})\big)$, where $c$ is `--min-coverage-fraction` (default `0.0`, i.e., union FOV support `W(x) >= 0.5`). Both magnitudes and `phasediff` use $M_{\text{valid}}$ so phase and magnitude never disagree at slab edges.
  - `magnitude1` (and `magnitude2`, if all inliers have `magnitude2`; if only a partial subset has `magnitude2`, omit `magnitude2` and log a warning): $\bar{M}(x) = \frac{\sum \tilde{M}_k(x)}{W(x)}$ where $M_{\text{valid}}(x)$ is true, else `0`.
  - `phasediff`: $\bar{\phi}(x) = \operatorname{atan2}\!\left(\sum \tilde{I}'_k(x),\; \sum \tilde{R}'_k(x)\right) \in [-\pi, \pi)$ where $M_{\text{valid}}(x)$ is true, else `0`.
- **Output `phasediff` NIfTI encoding**:
  - Encode $\bar{\phi}$ in a BIDS-standard representation that **round-trips cleanly through `sdcflows.utils.phasemanip.au2rads`** within $< 10^{-3}\text{ rad}$ (verified in unit tests and post-write check).
- **BIDS files written** (skipped in `--dry-run`):
  - `<output_dir>/sub-<id>/ses-<session_label>/fmap/sub-<id>_ses-<session_label>_phasediff.{nii.gz,json}`
  - `<output_dir>/sub-<id>/ses-<session_label>/fmap/sub-<id>_ses-<session_label>_magnitude1.{nii.gz,json}`
  - `<output_dir>/sub-<id>/ses-<session_label>/fmap/sub-<id>_ses-<session_label>_magnitude2.{nii.gz,json}` (when all inliers include `magnitude2`)
  - `phasediff.json` includes `EchoTime1`, `EchoTime2`, `IntendedFor` (all discovered BOLD runs), and scanner metadata fields shared across inputs (`Manufacturer`, `ManufacturersModelName`, `MagneticFieldStrength`, `PhaseEncodingDirection`, etc.)—strictly BIDS-valid keys only.
  - `magnitude1.json` / `magnitude2.json` include `EchoTime` (`EchoTime1` / `EchoTime2`) and shared scanner metadata.
  - Note on `sessions.tsv`: if `<output_dir>/sub-<id>/sub-<id>_sessions.tsv` exists, do **not** mutate it (preserving non-destructive guarantee), and log a clear warning noting that the user may want to add a `ses-<session_label>` row if running strict BIDS validation.
- **Companion outputs & visual HTML report in derivatives** (written even in `--dry-run`, with dry-run status clearly badged in the report):
  - Default layout (mirrors NiPreps / fMRIPrep derivatives conventions):
    - `<output_dir>/derivatives/meanfieldmap/dataset_description.json` (BIDS derivative descriptor)
    - `<output_dir>/derivatives/meanfieldmap/sub-<id>_ses-<session_label>_report.html` (self-contained HTML report with base64-embedded figures; placed in `--qc-dir` if `--qc-dir` is explicitly overridden)
    - `<qc_dir>/sub-<id>_ses-<session_label>_bids_filter.json`:
      ```json
      {
        "fmap": {
          "datatype": "fmap",
          "session": "meanfmap"
        }
      }
      ```
      (with `"session"` dynamically set to `<session_label>`)
    - `<qc_dir>/sub-<id>_ses-<session_label>_desc-qc_metrics.tsv`: per-run table (`session`, `run`, `filename`, `delta_te_s`, `mag_corr`, `mag_z`, `phase_rmse_rad`, `phase_z`, `global_phase_offset_rad`, `fov_overlap`, `status`, `reason`).
    - `<qc_dir>/sub-<id>_ses-<session_label>_desc-qc_report.png`: standalone multi-panel visual QC figure (also embedded in the HTML report).
  - **HTML report contents**:
    1. **Run summary header**: subject ID, output session label, dry-run/written status, counts of discovered / included / outlier / manually excluded runs, native vs. output grid shape and voxel size, `EchoTime1` / `EchoTime2` / $\Delta\text{TE}$, and `sdcflows` verification status.
    2. **Final mean fieldmap views**: orthogonal slice mosaics of the final mean `magnitude1` (and `magnitude2` if written), final mean `phasediff` (in radians / cyclic colormap), consensus brain mask contour overlay, and inlier FOV coverage count map $W(x)$.
    3. **Outlier diagnostics**: scatter/bar plots of `phase_rmse_rad`, `mag_corr`, and `fov_overlap` across runs with dashed threshold lines and outliers labeled, plus a full styled per-run metrics table highlighting rejected runs and rejection reasons.
    4. **Per-run aligned montage**: central axial slice thumbnails of every run's aligned `phasediff` and `magnitude1` bordered in green (included) or red (rejected/excluded) so the user can visually verify every outlier call.
    5. **fMRIPrep usage snippet**: exact ready-to-copy `--bids-filter-file` path and example `fmriprep` command targeting `ses-<session_label>`.
- **Post-write fMRIPrep compatibility check**:
  - Run `sdcflows.utils.wrangler.find_estimators` with the emitted `bids_filter.json` and confirm that exactly one `phasediff` estimator from `ses-<session_label>` is discovered and matched to all expected target BOLD runs.
  - When `output_dir == bids_dir`, verify directly against `bids_dir`. When `output_dir != bids_dir` (sparse overlay mode), build an ephemeral `tempfile.TemporaryDirectory()` symlink overlay combining `bids_dir/dataset_description.json`, symlinks to `bids_dir/sub-<id>/ses-*` (excluding `ses-<session_label>`), and a symlink to `<output_dir>/sub-<id>/ses-<session_label>`, and run `find_estimators` on that overlay so verification works end-to-end without touching `bids_dir` or polluting `output_dir`.

## 6. CLI Specification

```text
meanfieldmap BIDS_DIR --participant-label ID [OPTIONS]
```

| Option | Default | Description |
|---|---|---|
| `bids_dir` | *(required)* | Root of input BIDS dataset |
| `-p, --participant-label` | *(required)* | Subject label (with or without `sub-` prefix) |
| `-o, --output-dir` | `bids_dir` | BIDS root where `sub-<id>/ses-<session_label>/fmap/` is written |
| `--qc-dir` | `<output-dir>/derivatives/meanfieldmap/sub-<id>` | Directory for `bids_filter.json`, QC TSV, and QC figure |
| `--session-label` | `meanfmap` | Output BIDS session label (without `ses-` prefix) |
| `--voxel-size` | `1.0` | Target isotropic voxel size in mm (mutually exclusive with `--reference`) |
| `--reference` | `None` | Reference NIfTI image defining the exact target grid and affine |
| `--sessions` | `None` | Optional subset of input session labels to include |
| `--exclude` | `None` | Repeatable run identifier or filename substring to manually exclude |
| `--phase-z-thresh` | `3.5` | Modified z-score threshold for high circular phase residual |
| `--mag-z-thresh` | `3.5` | Modified z-score threshold for low magnitude correlation |
| `--min-mag-corr` | `0.70` | Absolute minimum magnitude correlation floor |
| `--min-fov-overlap` | `0.80` | Minimum consensus brain mask FOV overlap fraction |
| `--min-coverage-fraction` | `0.0` | Minimum fraction of inliers required per output voxel (`0.0` = union FOV `W >= 0.5`) |
| `--no-outlier-filter` | `False` | Compute QC metrics without rejecting any runs |
| `--threads` | `None` | Number of ITK/ANTs threads (`ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS`) |
| `--overwrite` | `False` | Overwrite existing `ses-<session_label>` output directory |
| `--dry-run` | `False` | Run full registration and outlier QC without writing BIDS session outputs |

## 7. Testing & Verification Strategy

1. **Synthetic unit & pipeline tests (`pytest`)**:
   - **Wrap-free complex averaging**: Synthetic 3D phase fields with deliberate $\pm\pi$ wrap planes rotated/shifted across runs; assert complex averaging recovers the true field without wrap-seam errors (whereas scalar averaging fails).
   - **Global phase-offset invariance**: Add arbitrary per-run constant phase offsets $\theta_k \in [-\pi, \pi)$ and assert recovered relative phase matches ground truth.
   - **Outlier rejection**: Inject (a) a phase-corrupted run (high-frequency noise or wrong gradient), (b) a magnitude-corrupted / misregistered run, and (c) a clipped-FOV run into a clean synthetic dataset; assert all three are flagged and excluded while clean runs are retained.
   - **Zero-outlier stability**: Clean synthetic runs with realistic noise produce 0 false rejections.
   - **Phase encoding round-trip**: Verify written `phasediff.nii.gz` round-trips through `sdcflows.utils.phasemanip.au2rads` within `< 1e-3 rad`.
   - **BIDS + SDCFlows end-to-end fixture**: Synthetic multi-session BIDS dataset verifying `IntendedFor`, `bids_filter.json`, `find_estimators` discovery, non-destructive preservation of original sessions, and idempotency when re-run.
2. **Real-data integration check (non-destructive)**:
   - Run `meanfieldmap /Volumes/extdata1/NSD/BIDS --participant-label 07 --output-dir <temp_dir>` (never mutating `/Volumes/extdata1/NSD/BIDS`), inspect the QC TSV and QC PNG visually, verify 39 input runs are discovered, verify output resolution is `1.0 mm` isotropic, and verify `sdcflows.utils.wrangler.find_estimators` recognizes the generated `ses-meanfmap`.

## 8. Left to the Builder

- Internal module layout under `src/meanfieldmap/` (e.g., `discovery.py`, `registration.py`, `averaging.py`, `outliers.py`, `bids_io.py`, `qc.py`, `cli.py`).
- Choice of CLI parser (`argparse` vs. `click`/`typer`).
- Exact `ants.registration` tuning parameters (metric bins, shrink factors, smoothing sigmas, deterministic random seed) and whether temporary resampled volumes are streamed from disk or held in compressed/masked form to bound memory.
- Exact `phasediff` output NIfTI dtype (`float32` radians vs. Siemens-scaled `int16`), provided it strictly passes the `sdcflows.utils.phasemanip.au2rads` round-trip accuracy requirement.
- Visual styling and HTML/CSS template polish for the self-contained derivative QC report (within the required sections listed in §5.6).
- Initializing git and creating `pyproject.toml` / `uv.lock` once implementation begins.

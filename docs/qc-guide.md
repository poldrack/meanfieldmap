# QC Report & Metrics Guide

Every run of `meanfieldmap` (including `--dry-run`) writes structured quality-control artifacts into `derivatives/meanfieldmap/` so you can audit every registration, phase alignment, and outlier decision before running fMRIPrep.

---

## Derivative Output Layout

By default (`--qc-dir` not set):

```text
<output-dir>/derivatives/meanfieldmap/
├── dataset_description.json                            # BIDS derivative descriptor
├── sub-<id>_ses-<session_label>_report.html            # Self-contained visual HTML report
└── sub-<id>/
    ├── sub-<id>_ses-<session_label>_bids_filter.json   # Ready for fmriprep --bids-filter-file
    ├── sub-<id>_ses-<session_label>_desc-qc_metrics.tsv
    ├── sub-<id>_ses-<session_label>_desc-qc_report.png
    └── sub-<id>_ses-<session_label>_desc-qc_montage.png
```

When `--qc-dir DIR` is specified, `bids_filter.json`, the TSV, both PNGs, and the HTML report are all written inside `DIR`. No non-BIDS files are ever written into `sub-<id>/ses-<session_label>/`.

---

## Columns in `desc-qc_metrics.tsv`

One row is written per discovered input fieldmap run (including manually excluded runs, which report `n/a` for numeric registration/outlier metrics):

| Column | Units / Values | Meaning |
|---|---|---|
| `session` | string | Source BIDS session label (without `ses-`). |
| `run` | string or `n/a` | Source BIDS `run` entity if present. |
| `filename` | string | Basename of the input `*_phasediff.nii.gz`. |
| `delta_te_s` | seconds | $\text{EchoTime2} - \text{EchoTime1}$ for the run. |
| `mag_corr` | `[-1, 1]` | Pearson correlation of aligned `magnitude1` vs. leave-one-out consensus inside the valid consensus brain mask $B_k$. Healthy runs are typically `> 0.90` (`0.98` median on 7T NSD `sub-07`). |
| `mag_z` | modified z-score | Robust z-score of `mag_corr` relative to the active cohort median and scaled MAD. Strongly negative values (`< -3.5`) indicate worse-than-typical magnitude alignment or contrast/dropout artifacts. |
| `phase_rmse_rad` | radians (`[0, π]`) | Magnitude-weighted wrap-free circular RMS discrepancy against the leave-one-out consensus phase over $B_k$. Healthy runs are typically `< 0.10–0.20 rad` (`0.04 rad` median on NSD `sub-07`). |
| `phase_z` | modified z-score | Robust z-score of `phase_rmse_rad` relative to the active cohort. Large positive values (`> +3.5`) indicate atypical B0 field structure (shim failure, susceptibility artifact, or corrupted phase). |
| `global_phase_offset_rad` | radians (`[-π, π]`) | Estimated spatially uniform phase shift $\theta_k$ removed before averaging. Large variation across sessions is normal (center-frequency drift) and is **not** penalized as an outlier. |
| `fov_overlap` | `[0, 1]` | Fraction of consensus brain mask voxels covered by the run's valid native slab FOV ($V_k > 0.99$). Values `< 0.80` indicate a heavily shifted or truncated fieldmap slab. |
| `status` | `included`, `outlier`, or `excluded` | Final disposition of the run (`excluded` = removed via `--exclude`). |
| `reason` | semicolon-delimited string or empty | Specific rule(s) triggered (e.g., `phase_z>3.5`, `mag_z<-3.5`, `mag_corr<0.70`, `fov_overlap<0.80`, or `manual_exclude`). |

---

## Reading the Self-Contained HTML Report

`sub-<id>_ses-<session_label>_report.html` embeds all figures as base64 PNGs with inline CSS (no external CDN links—opens offline in any browser) and contains five sections:

1. **Run Summary Header:**
   - Displays a prominent **`DRY RUN`** badge whenever `--dry-run` was used.
   - Summarizes counts of discovered, included, outlier, and manually excluded runs; native vs. output grid shape and voxel sizes; `EchoTime1` / `EchoTime2` / $\Delta\text{TE}$; whether `magnitude2` was averaged or omitted (with reason); and `sdcflows` verification status (**Passed**, **Failed**, or **Skipped (dry-run)**).
2. **Final Mean Fieldmap Views (`desc-qc_report.png`, top rows):**
   - **Row 1:** Sagittal, coronal, and axial mid-brain slices of the final mean `magnitude1` overlaid with the consensus brain mask contour. Check that cortical anatomy is crisp (not double-edged or blurred, which would indicate registration failure) and the mask cleanly encloses brain tissue.
   - **Row 2:** Orthogonal views of the final mean `phasediff` in a cyclic colormap (`twilight`, $[-\pi, \pi]$) where $-\pi$ and $+\pi$ share the same color so genuine phase wraps look smooth rather than stepped, alongside the axial inlier coverage count map $W(x)$ showing how many sessions contributed to each voxel.
3. **Outlier Diagnostics & Per-Run Table (`desc-qc_report.png`, bottom row + HTML table):**
   - Three scatter panels (`Circular Phase RMSE (rad)`, `Magnitude1 Correlation vs Consensus`, and `Brain Mask FOV Overlap`) plotting every evaluated run with dashed threshold lines and red labeled markers for flagged outliers.
   - Full styled table matching `desc-qc_metrics.tsv` with rejected/excluded rows highlighted.
4. **Per-Run Aligned Montage (`desc-qc_montage.png`):**
   - Paired axial slices of every run's aligned `magnitude1` and global-phase-aligned `phasediff`, framed in **green** (`included`) or **red** (`outlier` / `excluded`). Manually excluded runs not resampled into the cache show a clean placeholder tile.
   - Use this montage to visually confirm whether flagged outliers truly exhibit shim/phase/motion anomalies and whether any borderline included run should be manually excluded.
5. **fMRIPrep Invocation Snippet:**
   - Provides the exact `--bids-filter-file` path and a copy-pasteable `fmriprep` command targeting `ses-<session_label>` (with sparse-overlay merge guidance when `--output-dir` differs from `bids_dir`, or a dry-run reminder when `--dry-run` is active).

---

## Tuning Thresholds & Handling Borderline Runs

### Example: Real 7T NSD `sub-07` Run
On `/Volumes/extdata1/NSD/BIDS/sub-07` (39 GRE `phasediff` runs across 10 sessions, `2.16 × 2.16 × 3.6 mm` → `1.0 mm` isotropic):
- Typical included runs show `mag_corr ≈ 0.98` and `phase_rmse_rad ≈ 0.04 rad`.
- Runs from `ses-nsd10` with slightly different shim/phase residuals (`phase_z > 3.5`) are flagged automatically while retaining 36–37 high-consistency inliers.

### When to Adjust Flags

| Observation in QC Report | Suggested Action |
|---|---|
| Clean session with slightly different shim was flagged on `phase_z` even though its `phase_rmse_rad` is small (e.g., `< 0.08 rad`) and montage looks clean | Relax `--phase-z-thresh` (e.g., `4.5` or `5.0`), or disable automatic filtering with `--no-outlier-filter` if visual inspection confirms all runs are clean. |
| Subtle local artifact visible in montage was not caught automatically | Exclude the specific run with `--exclude <run_id>` (e.g., `--exclude ses-nsd10_run-01`) or tighten `--phase-z-thresh` / `--mag-z-thresh` (e.g., `2.5`–`3.0`). |
| Inferior cerebellum or superior vertex edge slices have low inlier count ($W(x) = 1\text{–}3$) and look noisy | Set `--min-coverage-fraction 0.5` so output voxels require at least 50% of inliers, or `--min-coverage-fraction 0.25` for a gentler edge trim. |
| Many runs flagged on `fov_overlap` because slice prescriptions vary widely in z | Lower `--min-fov-overlap` (e.g., `0.65`–`0.70`) and verify the resulting coverage map $W(x)$. |
| Only 1 good run remains in a small 2-session subject | Pass `--min-inliers 1` if you explicitly want to allow a single surviving run (not generally recommended for averaging). |

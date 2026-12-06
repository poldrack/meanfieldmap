# Methods & MRI Physics

This document explains the signal-processing, coordinate-geometry, and statistical design behind `meanfieldmap`.

---

## 1. Why Complex-Domain Averaging (Instead of Unwrapping Each Run First)?

A GRE `phasediff` image records the wrapped phase difference between two gradient echoes ($\Delta\text{TE} = \text{TE}_2 - \text{TE}_1$):

$$\phi(x) = \operatorname{wrap}\!\big(2\pi\,\Delta\text{TE}\,\Delta B_0(x) + \phi_0\big) \in [-\pi, \pi)$$

Two naive approaches fail on dense multi-session high-field (especially 7T) datasets:

1. **Scalar interpolation / averaging of wrapped phase:** Directly interpolating or averaging wrapped `phasediff` values across $\pm\pi$ wrap boundaries yields severe artifacts (for instance, averaging $+\pi - \epsilon$ and $-\pi + \epsilon$ produces $0$ instead of $\pi$, creating false zero-phase streaks along every wrap surface).
2. **Per-run 3D phase unwrapping before averaging:** Individual 7T fieldmaps with thick slices (e.g., `3.6 mm` in NSD) have lower SNR and steep susceptibility gradients near air–tissue interfaces (sinuses, ear canals, orbitofrontal cortex). Unwrapping every noisy run independently risks $2\pi$ branch-cut failures that poison the group mean or cause false outlier rejections.

`meanfieldmap` instead operates in the **complex phasor domain** (Approach A in the design spec):
- Every wrapped `phasediff` is represented as a smooth, continuous complex vector field $C_k(x) = M_k(x)\,e^{i\phi_k(x)}$.
- Rigid resampling, global phase-offset alignment, leave-one-out outlier scoring, and final averaging are all performed without ever unwrapping individual runs.
- fMRIPrep's `sdcflows` then unwraps a single high-SNR, isotropic, oversampled mean `phasediff` volume.

> **Constraint:** Because wrapped angles are averaged before dividing by $2\pi\Delta\text{TE}$, all averaged runs must share the same $\Delta\text{TE}$ (verified within `1e-5 s`).

---

## 2. Phase Conversion & `sdcflows.utils.phasemanip.au2rads` Compatibility

### Input Decoding (`phase.phasediff_to_radians`)

Scanner vendors and DICOM-to-NIfTI converters encode `phasediff` images differently. `phasediff_to_radians` inspects the NIfTI data type and effective header scaling (`img.dataobj.slope`, `img.dataobj.inter`):

| Input Encoding | Detection Rule | Conversion to Radians |
|---|---|---|
| **Siemens scaled `int16`** (e.g., NSD `dcm2niix`: raw `0..4094`, `scl_slope=2.0`, `scl_inter=-4096.0`) | Integer dtype with `slope ≈ 2.0`, `inter ≈ -4096.0` | $\phi = \text{fdata} \cdot \frac{\pi}{4096}$ |
| **Siemens signed 12-bit integer** (`-4096..+4094`) | Integer dtype, unit scaling, `min ∈ [-4096.5, 0)`, `max ≤ 4096.5`, `max(|min|, |max|) > 2048.5` | $\phi = \text{fdata} \cdot \frac{\pi}{4096}$ |
| **Float radians** | Float dtype, unit scaling, values within $[-\pi, 2\pi]$ | $\phi = \text{fdata}$ |
| **Other arbitrary units** (e.g., unsigned `[0, 4095]`, signed 12-bit `[-2048, +2047]`, non-unit scaled) | Fallback | Delegates directly to `sdcflows.utils.phasemanip.au2rads` |

All paths wrap the final result cleanly into `[-pi, pi)` as `float32`. Bypassing `au2rads`'s volume-wide min–max stretch on Siemens `[-4096, +4092]` images prevents a $\pi$ phase shift and partial-range scaling distortion while preserving exact agreement with `au2rads` on arbitrary-unit inputs.

### Output Encoding & Global Phase Zero-Centering

`sdcflows.utils.phasemanip.au2rads` rescales any input `phasediff.nii.gz` linearly from its volume-wide `[data.min(), data.max()]` onto `[0, 2π]`. On a masked mean fieldmap where invalid background voxels are strictly `0.0`, a non-wrapping field whose brain phase stayed strictly positive (e.g., `[+0.7, +2.3]` rad) would be stretched by `au2rads` from `[0, 2.3]` to `[0, 2π]`—multiplying distortion by ~2.7× in fMRIPrep!

`meanfieldmap` eliminates this failure mode cleanly in two coordinated steps:
1. In `averaging.compute_final_averages`, the final inlier complex sum $S$ is rotated by $e^{-i\bar{\phi}_{\text{global}}}$, where $\bar{\phi}_{\text{global}} = \arg\!\left(\sum_{x \in B \cap M_{\text{valid}}} S(x)\right)$, centering the consensus brain phase around **`0 rad`** (a spatially constant global phase shift is physically invariant for EPI distortion and demeaned by SDCFlows anyway).
2. In `phase.radians_to_phasediff_image`, the centered phase is wrapped into `[0, 2π)` as `float32` (`scl_slope=1.0`, `scl_inter=0.0`, `qform`/`sform` code `1`), with `0.0` outside the shared valid support mask `M_valid`.

Because any continuous brain field centered at `0 rad` has both slightly positive values ($+\epsilon \mapsto +\epsilon \approx 0$) and slightly negative values ($-\epsilon \mapsto 2\pi - \epsilon \approx 2\pi$), the volume naturally spans `[0, ~2π)` while keeping background voxels strictly `0.0`. On NSD `sub-07`, round-tripping the written `phasediff.nii.gz` through `sdcflows.utils.phasemanip.au2rads` achieves a maximum error of `9.54 × 10⁻⁷ rad` (over 1,000× tighter than the `< 1e-3 rad` spec target).

---

## 3. Magnitude Normalization & Foreground Masking

### Otsu Foreground Mask (`phase.compute_foreground_mask`)
For any 3D magnitude volume:
1. Restrict to positive finite voxels (`mag > 0`) and compute a 256-bin 1D Otsu threshold (averaging tied maximizing bins for scale invariance).
2. Keep the largest 3D connected component (`scipy.ndimage.label`) to reject background noise islands.
3. Fill internal 3D cavities (`scipy.ndimage.binary_fill_holes`).

### Session-to-Session Gain Normalization (`phase.normalize_magnitudes`)
Scanner receiver gain and `TxRefAmp` can vary across sessions. For each run $k$:
- Compute the median foreground intensity $m_k$ of `magnitude1` inside its Otsu mask.
- Let $\bar{m} = \operatorname{median}_k(m_k)$.
- Scale `magnitude1` (clamped $\ge 0$) by $\bar{m} / m_k$, and scale `magnitude2` (when present) by the **same** `magnitude1` factor $\bar{m} / m_k$ so the $T_2^*$ echo-decay ratio between echo 1 and echo 2 is preserved.

---

## 4. Unbiased Rigid-Body Template & Oversampled Grid (`registration.py`)

Only **6-DOF rigid-body transforms** are used—single-subject adult head geometry is rigid across sessions, and deformable warps risk distorting physical $B_0$ field geometry.

1. **N4 Bias Correction (Registration Working Copy Only):** At 7T, strong $B_1$ receive-coil shading can pull intensity-based registration. Each `magnitude1` is N4-corrected via `ants.n4_bias_field_correction` inside its foreground mask solely to drive rigid alignment. Averaging always uses the non-N4'd, gain-normalized magnitudes.
2. **Medoid Initial Reference:** Rather than anchoring on an arbitrary first session, `select_medoid_index` computes each run's physical RAS foreground center-of-mass and selects the run closest to the coordinate-wise median center-of-mass.
3. **Pass 1 Registration & SE(3) Pose Recentering:**
   - Every N4 `magnitude1` is rigidly registered (`ants.registration(..., type_of_transform="Rigid")`) to the medoid.
   - Each ITK rigid pull transform $T_k^{\text{pull}}$ (incorporating ITK's rotation pivot `fixed_parameters`) is converted to a $4 \times 4$ LPS matrix $M_k = (R_k, t_k)$.
   - The group mean rotation $\bar{R} \in SO(3)$ is computed via SVD polar projection of $\sum_k R_k$ (enforcing $\det(\bar{R}) = +1$), and combined with the mean translation $\bar{t}$ into the recentering matrix $G_{\text{LPS}}$.
   - Conjugating $G_{\text{LPS}}$ into RAS space (`RAS_TO_LPS @ G_LPS @ RAS_TO_LPS`) recenters the medoid orientation/origin to the **unbiased mean head pose** across sessions.
4. **Oversampled Template Grid:**
   - Default mode (`--voxel-size`, default `1.0 mm`): transforms all native volume corners into the recentered template frame, computes the union physical bounding box, pads by 2 voxels on each face, and builds an isotropic `voxel_size` grid preserving the recentered oblique/LAS handedness.
   - All N4 `magnitude1` images are resampled with coverage-weighted averaging onto this oversampled grid to form the Pass-1 mean template.
5. **Pass 2 Refinement:** Every native N4 `magnitude1` is registered directly to the Pass-1 oversampled mean template, yielding per-run rigid transforms $T_k^{\text{tpl}}$.
6. **Optional `--reference <nii.gz>` Alignment:**
   - If `--reference` is provided (collapsing 4D images to their 3D temporal mean), the Pass-2 mean N4 template is rigidly registered to the 3D reference using Mattes Mutual Information ($T_{\text{tpl}\to\text{ref}}$).
   - Transforms are composed as $[T_{\text{tpl}\to\text{ref}},\, T_k^{\text{tpl}}]$ so every native run is resampled **once** directly onto `--reference`'s exact grid and affine without double interpolation.
7. **Consensus Brain Mask $B$:** Computed via `compute_foreground_mask` on the Pass-2 coverage-weighted mean `magnitude1` in target space.

---

## 5. Magnitude-Weighted Complex Resampling & Global Phase Alignment (`averaging.py`)

For each run $k$, in native space:

$$R_k = M_k \cos(\phi_k), \qquad I_k = M_k \sin(\phi_k), \qquad V_k \equiv 1$$

where $M_k \ge 0$ is the gain-normalized `magnitude1` and $V_k$ is a valid-FOV indicator. Weighting by $M_k$ **before** linear resampling provides two physical benefits:
- Near brain/air boundaries, random air-voxel phase (`M_k ≈ 0`) is automatically suppressed instead of bleeding into cortical edge voxels.
- Across sessions, higher-SNR voxels naturally receive greater weight in the complex sum.

Resampled `float32` volumes (`mag1`, optional `mag2`, `real`, `imag`, `valid_fov`) are streamed to disk in a temporary `ResampledRunCache` (`.npz` per run) so peak RAM stays bounded even for 40+ runs at `1.0 mm` isotropic.

### 2-Pass Leave-One-Out Global Phase-Offset Alignment

Between sessions, center-frequency drift / 0th-order shim changes add a spatially uniform phase offset $\theta_k$ that would cause destructive interference in complex averaging if unaligned.

- **Pass 1:** Select the initial reference run $C_{\text{ref}}$ with highest `magnitude1` correlation to the active mean `magnitude1` inside $B$. For each run $k$, estimate the circular phase offset inside $B_k = B \cap (V_k > 0.99)$:
  $$\theta_k = \operatorname{atan2}\!\left(\sum_{x \in B_k} \operatorname{Im}\!\big(C_{\text{ref}}^*(x)\,\tilde{C}_k(x)\big),\; \sum_{x \in B_k} \operatorname{Re}\!\big(C_{\text{ref}}^*(x)\,\tilde{C}_k(x)\big)\right)$$
  and rotate $\tilde{C}'_k = \tilde{C}_k\,e^{-i\theta_k}$. A coherence guard retries up to the top 5 magnitude-correlated reference candidates if the initial Pass-1 complex coherence is `< 0.5` (preventing a phase-corrupted run with clean magnitude from collapsing Pass 1).
- **Pass 2:** Accumulate $S = \sum_{k \in \text{active}} \tilde{C}'_k$ and re-estimate every $\theta_k$ against the **leave-one-out** consensus $S_{-k} = S - \tilde{C}'_k$ so no single run biases its own alignment.

---

## 6. Dual-Criterion 2-Pass Outlier Detection (`outliers.py`)

For every run $k$, three quality metrics are computed inside $B_k = B \cap (V_k > 0.99)$ against the leave-one-out consensus of active runs (evaluated where both run $k$ and other runs have valid coverage, `other_v > 0.5`):

1. **FOV overlap (`fov_overlap`):** Fraction of consensus brain mask voxels covered by run $k$'s valid slab FOV ($V_k > 0.99$).
2. **Magnitude similarity (`mag_corr`):** Pearson correlation between $\tilde{M}_k$ and the leave-one-out mean magnitude $\bar{M}_{-k}$ over $B_k$. Catches gross motion blur, signal dropout, coil issues, or misregistration.
3. **Wrap-free circular phase residual (`phase_rmse_rad`):** Magnitude-weighted circular RMS angular discrepancy (in radians) between $\arg(\tilde{C}'_k)$ and the leave-one-out consensus phase $\bar{\phi}_{-k} = \arg(S_{-k})$:
   $$\text{phase\_rmse}_k = \sqrt{\frac{\sum_{x \in B_k} \tilde{M}_k(x)\,\left[\operatorname{angle}\!\big(e^{i(\arg(\tilde{C}'_k(x)) - \bar{\phi}_{-k}(x))}\big)\right]^2}{\sum_{x \in B_k} \tilde{M}_k(x)}}$$
   Catches shim failures, phase artifacts, and corrupted gradient-echo phase reconstructions.

### Robust Modified Z-Scores & 2-Pass Refinement

Modified z-scores use the scaled median absolute deviation with a positive floor $\epsilon = 10^{-3}$ (preventing division by zero or infinite z-scores when all clean runs are nearly identical):

$$z(x) = \frac{x - \operatorname{median}(x_{\text{active}})}{\max\!\big(1.4826 \cdot \operatorname{median}(|x_{\text{active}} - \operatorname{median}(x_{\text{active}})|),\; 10^{-3}\big)}$$

A run is flagged as an `outlier` if any condition triggers:
- `phase_z > --phase-z-thresh` (default `3.5`)
- `mag_z < -(--mag-z-thresh)` (default `3.5`)
- `mag_corr < --min-mag-corr` (default `0.70`)
- `fov_overlap < --min-fov-overlap` (default `0.80`)

If Pass 1 flags one or more runs (and at least `--min-inliers` survive), Pass 2 recomputes the consensus, global phase offsets, and reference medians/MADs strictly over the Pass-1 survivors and re-evaluates all runs—ensuring a severe outlier cannot mask a secondary outlier or skew borderline runs. (In small cohorts where an extreme magnitude outlier drags clean runs below `min_mag_corr` in Pass 1, a core-survivor peeling guard isolates the worst magnitude outlier before Pass 2.)

---

## 7. Final Inlier Averaging & Shared Support Mask

Streaming over surviving inliers only:
- Valid coverage weight: $W(x) = \sum_{k \in \text{inliers}} V_k(x)$.
- Shared support mask: $M_{\text{valid}}(x) = \big(W(x) \ge \max(0.5,\; c \cdot N_{\text{inliers}})\big)$, where $c$ is `--min-coverage-fraction` (default `0.0`).
- `magnitude1` (and `magnitude2`, written only if **every** surviving inlier has `magnitude2`; otherwise omitted with a warning):
  $$\bar{M}(x) = \begin{cases} \frac{\sum_{k \in \text{inliers}} \tilde{M}_k(x)}{W(x)} & \text{if } M_{\text{valid}}(x) \\ 0 & \text{otherwise} \end{cases}$$
- `phasediff`: $\bar{\phi}(x) = \arg\!\big(S(x)\,e^{-i\bar{\phi}_{\text{global}}}\big)$ on $M_{\text{valid}}$, else `0`, encoded to `[0, 2π)` float32 NIfTI.

JSON sidecars (`phasediff.json`, `magnitude1.json`, optional `magnitude2.json`) contain only strictly BIDS-valid keys: `EchoTime1`/`EchoTime2`/`EchoTime`, sorted subject-relative `IntendedFor` paths, and standard scanner metadata fields (`Modality`, `MagneticFieldStrength`, `ImagingFrequency`, `Manufacturer`, `ManufacturersModelName`, `ReceiveCoilName`, `PhaseEncodingDirection`, `MRAcquisitionType`, `PulseSequenceDetails`, `ScanningSequence`, `SequenceVariant`, `FlipAngle`, `RepetitionTime`, `PatientPosition`) whose values agree across all surviving inlier runs.

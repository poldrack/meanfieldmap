# `meanfieldmap` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `meanfieldmap`, a pure-Python single-subject multi-session BIDS CLI tool that rigidly aligns GRE `phasediff` + `magnitude` fieldmaps across sessions into an unbiased oversampled space, filters outliers, averages in the complex phase domain, and writes an fMRIPrep-ready `ses-meanfmap` BIDS session plus a companion `bids_filter.json` and self-contained HTML QC report in `derivatives/meanfieldmap/`.

**Architecture:** Modular Python package (`src/meanfieldmap/`) managed with `uv` (Python 3.12) separating BIDS discovery (`pybids`), phase conversion & post-write fMRIPrep verification (`sdcflows`), unbiased rigid registration & N4 conditioning (`antspyx`), wrap-free magnitude-weighted complex resampling/averaging, 2-pass leave-one-out robust MAD outlier rejection, BIDS output writing, and derivative HTML/PNG/TSV QC reporting.

**Tech Stack:** Python 3.12 (`uv`, `hatchling`), `antspyx`, `sdcflows`, `pybids`, `nibabel`, `numpy`, `scipy`, `matplotlib`, `pytest`.

**Spec:** `docs/superpowers/specs/2026-12-06-meanfieldmap-design.md`

## Global Constraints

- `requires-python = ">=3.11,<3.13"` (provision Python 3.12 via `uv`; host system `python3` is 3.14).
- Pure Python managed with `uv`; zero external FSL, ANTs CLI, or Docker runtime dependencies.
- Never modify existing BIDS session directories, existing `fmap/*.json` sidecars, or existing `sub-<id>_sessions.tsv`.
- Never write non-BIDS files (`bids_filter.json`, QC TSV, QC PNG/HTML) inside `sub-<id>/ses-<session_label>/`.
- Always exclude `--session-label` from input fieldmap discovery and target BOLD discovery (idempotency).
- Require matching $\Delta\text{TE} = \text{EchoTime2} - \text{EchoTime1}$ across all candidate runs within `1e-5 s` (`0.01 ms`), failing with an informative grouped summary otherwise.
- Output `phasediff` NIfTI must round-trip through `sdcflows.utils.phasemanip.au2rads` within `< 1e-3 rad`.
- All final outputs (`magnitude1`, `magnitude2`, `phasediff`) must share the exact same valid-FOV support mask $M_{\text{valid}} = (W \ge \max(0.5,\, c \cdot N_{\text{inliers}}))$.
- Real-data validation against `/Volumes/extdata1/NSD/BIDS/sub-07` MUST write only to a temporary `--output-dir`, never mutating `/Volumes/extdata1/NSD/BIDS`.

## Review Focus

1. **Zero-MAD near-identical runs** — When clean runs have near-zero variance in `mag_corr` or `phase_rmse_rad`, MAD must apply a safe floor $\epsilon$ so floating-point noise never produces infinite z-scores or false outlier rejections (pinned in Task 4).
2. **Siemens scaled `phasediff` headers (`scl_slope=2.0, scl_inter=-4096.0`, `int16` `0..4094`)** — `phasediff_to_radians` and `radians_to_phasediff_image` must match `sdcflows.utils.phasemanip.au2rads` without a factor-of-2 or $\pi$ phase error, including across $\pm\pi$ wrap boundaries (pinned in Task 2).
3. **Partial `magnitude2` presence across runs** — Whether to write `magnitude2` must be decided on *surviving inliers* only: omit `magnitude2` with a warning if incomplete among inliers, and write `magnitude2` normally if only a rejected outlier lacked it (pinned in Task 4 & Task 5).
4. **Re-run / `--overwrite` hygiene** — Without `--overwrite`, an existing `ses-<session_label>` must abort before writing; with `--overwrite`, the existing session must be excluded from input discovery and replaced cleanly with no stale leftover files (e.g., old `magnitude2`) (pinned in Task 1 & Task 5).
5. **Prefix normalization and pre-existing `sessions.tsv`** — Passing `--participant-label sub-07` or `--session-label ses-meanfmap` must normalize to `07` / `meanfmap` (no `sub-sub-07` / `ses-ses-meanfmap`), and a pre-existing `sub-07_sessions.tsv` must stay byte-for-byte untouched while logging a warning (pinned in Task 5 & Task 7).

---

## File Map

- Create: `.gitignore`, `.python-version`, `pyproject.toml`, `README.md`
- Create: `src/meanfieldmap/__init__.py` — package version
- Create: `src/meanfieldmap/models.py` — typed dataclasses for runs, config, metrics, and pipeline results
- Create: `src/meanfieldmap/discovery.py` — `BIDSLayout` discovery, entity pairing, filtering, $\Delta\text{TE}$ validation, target BOLD discovery
- Create: `src/meanfieldmap/phase.py` — `au2rads` conversion, verified `phasediff` NIfTI encoding, Otsu foreground magnitude normalization
- Create: `src/meanfieldmap/registration.py` — N4 working copy, medoid selection, 2-pass unbiased rigid template with SE(3) recentering, oversampled grid / `--reference` alignment, consensus brain mask
- Create: `src/meanfieldmap/averaging.py` — magnitude-weighted complex resampling, 2-pass global phase-offset alignment, streaming final inlier averaging with shared support mask
- Create: `src/meanfieldmap/outliers.py` — 2-pass leave-one-out robust MAD/z-score dual-criterion outlier filtering
- Create: `src/meanfieldmap/bids_io.py` — BIDS session writer, sparse overlay handling, `bids_filter.json`, derivative `dataset_description.json`, `sdcflows.utils.wrangler.find_estimators` verification
- Create: `src/meanfieldmap/qc.py` — QC metrics TSV, multi-panel matplotlib QC figure, self-contained HTML derivative report
- Create: `src/meanfieldmap/pipeline.py` — end-to-end `run_pipeline` orchestrator
- Create: `src/meanfieldmap/cli.py` — `argparse` CLI entry point (`meanfieldmap`)
- Create: `tests/conftest.py`, `tests/test_discovery.py`, `tests/test_phase.py`, `tests/test_registration.py`, `tests/test_averaging_outliers.py`, `tests/test_bids_io.py`, `tests/test_qc.py`, `tests/test_cli_pipeline.py`

---

### Task 1: Project Scaffolding, Data Models, and BIDS Discovery

**Files:**
- Create: `.gitignore`
- Create: `.python-version`
- Create: `pyproject.toml`
- Create: `src/meanfieldmap/__init__.py`
- Create: `src/meanfieldmap/models.py`
- Create: `src/meanfieldmap/discovery.py`
- Create: `tests/conftest.py`
- Create: `tests/test_discovery.py`

**Interfaces:**
- Consumes: none (foundation task)
- Produces:
  - `src/meanfieldmap/models.py`:
    - `FieldmapRun(run_id: str, session: str, run: str | None, phasediff_path: Path, phasediff_json_path: Path, magnitude1_path: Path, magnitude1_json_path: Path, magnitude2_path: Path | None, magnitude2_json_path: Path | None, echo_time1: float, echo_time2: float, delta_te: float, metadata: dict[str, Any], mag1_metadata: dict[str, Any], mag2_metadata: dict[str, Any] | None)`
    - `DiscoveryResult(subject: str, runs: list[FieldmapRun], excluded_runs: list[tuple[FieldmapRun, str]], intended_for: list[str], echo_time1: float, echo_time2: float, delta_te: float, skipped_non_phasediff: list[Path])`
    - `RunMetrics(run_id: str, session: str, run: str | None, filename: str, delta_te_s: float, mag_corr: float, mag_z: float, phase_rmse_rad: float, phase_z: float, global_phase_offset_rad: float, fov_overlap: float, status: Literal["included", "outlier", "excluded"], reason: str)`
    - `PipelineConfig(...)` (all CLI options in Spec §6, with normalized `participant_label` and `session_label`)
    - `PipelineResult(config: PipelineConfig, discovery: DiscoveryResult, metrics: list[RunMetrics], output_files: dict[str, Path], qc_files: dict[str, Path], sdcflows_verified: bool | None)`
  - `src/meanfieldmap/discovery.py`:
    - `normalize_entity_label(label: str, prefix: str) -> str`
    - `discover_subject_data(bids_dir: Path, participant_label: str, session_label: str = "meanfmap", sessions: list[str] | None = None, exclude: list[str] | None = None, delta_te_tol: float = 1e-5, min_runs: int = 2) -> DiscoveryResult`

- [ ] **Step 1: Initialize git repo, `pyproject.toml`, `.python-version`, `.gitignore`, and install environment via `uv`**
  - Run `git init` in workspace root.
  - Create `.python-version` containing `3.12`.
  - Create `.gitignore` ignoring `.venv/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, `dist/`, `*.egg-info/`, `.DS_Store`.
  - Create `pyproject.toml` using `hatchling`, `name = "meanfieldmap"`, `requires-python = ">=3.11,<3.13"`, dependencies `["antspyx", "sdcflows", "pybids", "nibabel", "numpy", "scipy", "matplotlib"]`, dev dependency `["pytest"]`, and console script `meanfieldmap = "meanfieldmap.cli:main"`.
  - Create minimal `src/meanfieldmap/__init__.py` defining `__version__ = "0.1.0"`.
  - Run `uv sync --dev` and verify `uv run python -c "import ants, sdcflows, bids, nibabel, scipy, matplotlib; print('OK')"` prints `OK`.

- [ ] **Step 2: Create `src/meanfieldmap/models.py` and shared synthetic BIDS fixture helpers in `tests/conftest.py`**
  - Implement dataclasses `FieldmapRun`, `DiscoveryResult`, `RunMetrics`, `PipelineConfig`, `PipelineResult` in `src/meanfieldmap/models.py`.
  - In `tests/conftest.py`, add helper `make_synthetic_bids(tmp_path, ...)` that creates a valid multi-session BIDS tree (`dataset_description.json`, `sub-01/ses-01..03/fmap/` with Siemens-scaled `phasediff`, `magnitude1`, optional `magnitude2`, plus `func/*_bold.nii.gz`, `*_sbref.nii.gz`, and optional `part-phase_bold.nii.gz`).

- [ ] **Step 3: Write failing tests in `tests/test_discovery.py`**

```python
def test_discovers_all_phasediff_including_unlinked_and_excludes_target_session(tmp_path):
    bids_dir = make_synthetic_bids(tmp_path, include_unlinked_fmap=True, include_existing_meanfmap=True)
    res = discover_subject_data(bids_dir, participant_label="sub-01", session_label="ses-meanfmap")
    assert res.subject == "01"
    assert all(r.session != "meanfmap" for r in res.runs)
    assert any(r.run_id.endswith("unlinked") or "IntendedFor" not in r.metadata for r in res.runs)
    assert len(res.runs) == 4  # 3 linked + 1 unlinked, excluding ses-meanfmap

def test_intended_for_includes_only_magnitude_bold_not_sbref_or_part_phase(tmp_path):
    bids_dir = make_synthetic_bids(tmp_path, include_sbref=True, include_part_phase_bold=True)
    res = discover_subject_data(bids_dir, participant_label="01")
    assert len(res.intended_for) > 0
    assert all(p.endswith("_bold.nii.gz") for p in res.intended_for)
    assert all("_sbref.nii.gz" not in p for p in res.intended_for)
    assert all("part-phase" not in p for p in res.intended_for)
    assert res.intended_for == sorted(res.intended_for)

def test_mixed_delta_te_raises_informative_error(tmp_path):
    bids_dir = make_synthetic_bids(tmp_path, mismatched_delta_te_session="02")
    with pytest.raises(ValueError, match=r"Delta TE|delta_te|EchoTime"):
        discover_subject_data(bids_dir, participant_label="01")

def test_sessions_and_exclude_filters_and_non_phasediff_warning(tmp_path, caplog):
    bids_dir = make_synthetic_bids(tmp_path, include_pepolar_epi=True)
    res = discover_subject_data(bids_dir, participant_label="01", sessions=["01", "02"], exclude=["ses-02_run-01"])
    assert all(r.session in {"01", "02"} for r in res.runs)
    assert len(res.excluded_runs) == 1
    assert len(res.skipped_non_phasediff) >= 1
    assert "non-phasediff" in caplog.text.lower() or "skipping" in caplog.text.lower()
```

- [ ] **Step 4: Run failing tests**
  - Run: `uv run pytest tests/test_discovery.py -v`
  - Expected: FAIL (`ModuleNotFoundError` / `ImportError`).

- [ ] **Step 5: Implement `src/meanfieldmap/discovery.py`**
  - Implement `normalize_entity_label(label: str, prefix: str) -> str` stripping optional `f"{prefix}-"`.
  - Implement `discover_subject_data(...)`:
    - Build `bids.BIDSLayout(bids_dir, validate=False, derivatives=False)`.
    - Query all `datatype="fmap"` NIfTIs for `subject`, excluding `session == norm_session_label`.
    - Partition into `suffix == "phasediff"` vs other suffixes (record `skipped_non_phasediff` and log warning).
    - For each `phasediff`, resolve sibling `magnitude1` (required; skip with warning if absent or missing `EchoTime1`/`EchoTime2`) and optional `magnitude2` by matching BIDS entities (`session`, `acq`, `rec`, `dir`, `run`) in the same `fmap/` directory.
    - Apply `--sessions` (normalized) and `--exclude` (substring match on run ID or filename, storing excluded runs in `excluded_runs` with reason `"manual_exclude"`).
    - Verify all remaining candidate runs share $\Delta\text{TE}$ within `delta_te_tol` (`1e-5`); if not, raise `ValueError` listing each distinct `(EchoTime1, EchoTime2, delta_te)` group and run count.
    - Require `len(runs) >= min_runs` (`2`).
    - Query all `datatype="func"`, `suffix="bold"`, `extension=[".nii", ".nii.gz"]` for `subject`, excluding `session == norm_session_label` and excluding `entities.get("part") == "phase"`, converting paths to POSIX subject-relative strings (`ses-.../func/..._bold.nii.gz`) sorted deterministically.

- [ ] **Step 6: Run tests and verify pass**
  - Run: `uv run pytest tests/test_discovery.py -v`
  - Expected: PASS (all tests green).

- [ ] **Step 7: Commit**
  - `git add .gitignore .python-version pyproject.toml uv.lock src/meanfieldmap/__init__.py src/meanfieldmap/models.py src/meanfieldmap/discovery.py tests/conftest.py tests/test_discovery.py`
  - `git commit -m "feat: scaffold project, data models, and BIDS phasediff discovery"`

---

### Task 2: Phase Conversion (`au2rads`), Verified Encoding, and Magnitude Normalization

**Files:**
- Create: `src/meanfieldmap/phase.py`
- Create: `tests/test_phase.py`

**Interfaces:**
- Consumes: `sdcflows.utils.phasemanip.au2rads`, `nibabel`, `numpy`, `scipy`
- Produces:
  - `src/meanfieldmap/phase.py`:
    - `phasediff_to_radians(path: Path) -> tuple[np.ndarray, nib.Nifti1Image]` (returns float32 array wrapped to $[-\pi, \pi)$ and source image)
    - `radians_to_phasediff_image(radians: np.ndarray, affine: np.ndarray, valid_mask: np.ndarray | None = None) -> nib.Nifti1Image`
    - `compute_foreground_mask(mag: np.ndarray) -> np.ndarray` (boolean Otsu + largest connected component mask)
    - `normalize_magnitudes(mag1_list: list[np.ndarray], mag2_list: list[np.ndarray | None] | None = None) -> tuple[list[np.ndarray], list[np.ndarray | None], list[float], float]` (returns normalized `mag1` arrays, normalized `mag2` arrays scaled by `mag1`'s factor, per-run scale factors, and group median intensity $\bar{m}$)

- [ ] **Step 1: Inspect installed `sdcflows.utils.phasemanip.au2rads` signature and behavior**
  - Run: `uv run python -c "import inspect; from sdcflows.utils.phasemanip import au2rads; print(inspect.getsource(au2rads))"`
  - Record exact input/output contract (path-based vs array-based, output range `[0, 2*pi)` vs `[-pi, pi)`, how it handles `scl_slope`/`scl_inter` and float radians) to guide exact implementation in Step 4.

- [ ] **Step 2: Write failing tests in `tests/test_phase.py`**

```python
def test_siemens_scaled_phasediff_roundtrip_via_au2rads(tmp_path):
    # Siemens NSD-like encoding: raw int16 0..4094 with scl_slope=2.0, scl_inter=-4096.0 -> [-4096, +4092]
    true_rad = np.linspace(-np.pi + 0.01, np.pi - 0.01, 16 * 16 * 8, dtype=np.float32).reshape(16, 16, 8)
    raw = np.round((true_rad / np.pi * 4096.0 + 4096.0) / 2.0).astype(np.int16)
    img = nib.Nifti1Image(raw, np.eye(4))
    img.header.set_slope_inter(2.0, -4096.0)
    in_path = tmp_path / "in_phasediff.nii.gz"
    nib.save(img, in_path)

    rad, _ = phasediff_to_radians(in_path)
    diff = np.angle(np.exp(1j * (rad - true_rad)))
    assert np.max(np.abs(diff)) < 2e-3

    out_img = radians_to_phasediff_image(rad, np.eye(4))
    out_path = tmp_path / "out_phasediff.nii.gz"
    nib.save(out_img, out_path)

    roundtrip_rad, _ = phasediff_to_radians(out_path)
    rt_diff = np.angle(np.exp(1j * (roundtrip_rad - rad)))
    assert np.max(np.abs(rt_diff)) < 1e-3

def test_normalize_magnitudes_equalizes_gain_and_preserves_echo_ratio():
    base = np.zeros((16, 16, 8), dtype=np.float32)
    base[4:12, 4:12, 2:6] = 100.0
    m1 = [base * 1.0, base * 3.0, base * 2.0]
    m2 = [base * 0.6, base * 1.8, base * 1.2]
    norm1, norm2, scales, group_med = normalize_magnitudes(m1, m2)
    assert np.isclose(group_med, 200.0, rtol=1e-2)
    for n1, n2 in zip(norm1, norm2):
        assert np.isclose(np.median(n1[base > 0]), 200.0, rtol=1e-2)
        assert np.isclose(np.median(n2[base > 0]) / np.median(n1[base > 0]), 0.6, rtol=1e-3)
```

- [ ] **Step 3: Run failing tests**
  - Run: `uv run pytest tests/test_phase.py -v`
  - Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 4: Implement `src/meanfieldmap/phase.py`**
  - `phasediff_to_radians(path)`: invoke `sdcflows.utils.phasemanip.au2rads` (writing to a temporary file if `au2rads` is file-to-file), load the resulting radians array, wrap cleanly into $[-\pi, \pi)$ via `np.angle(np.exp(1j * data)).astype(np.float32)`, and return `(rad, src_img)`.
  - `radians_to_phasediff_image(radians, affine, valid_mask=None)`: zero out `~valid_mask` if supplied, encode using the exact representation verified to round-trip through `au2rads` with `< 1e-3 rad` error (e.g., `float32` radians or Siemens `int16` scaled, setting `qform`/`sform` codes to 1).
  - `compute_foreground_mask(mag)`: compute 1D Otsu threshold on positive voxels (`mag > 0`), take largest connected component via `scipy.ndimage.label`, and fill 3D holes via `scipy.ndimage.binary_fill_holes`.
  - `normalize_magnitudes(mag1_list, mag2_list=None)`: compute per-run foreground median $m_k$, group median $\bar{m} = \text{median}(\{m_k\})$, clamp negative values to 0, scale each `mag1_k` (and `mag2_k` if present) by $\bar{m}/m_k$.

- [ ] **Step 5: Run tests and verify pass**
  - Run: `uv run pytest tests/test_phase.py -v`
  - Expected: PASS.

- [ ] **Step 6: Commit**
  - `git add src/meanfieldmap/phase.py tests/test_phase.py`
  - `git commit -m "feat: add sdcflows au2rads phase conversion, round-trip encoding, and magnitude normalization"`

---

### Task 3: Unbiased Rigid-Body Template, Oversampled Grid, `--reference` Alignment, and Consensus Brain Mask

**Files:**
- Create: `src/meanfieldmap/registration.py`
- Create: `tests/test_registration.py`

**Interfaces:**
- Consumes: `ants` (`antspyx`), `nibabel`, `numpy`, `scipy`, `src/meanfieldmap/phase.py:compute_foreground_mask`
- Produces:
  - `src/meanfieldmap/registration.py`:
    - `TemplateRegistrationResult(target_grid_path: Path, target_affine: np.ndarray, target_shape: tuple[int, int, int], transforms: dict[str, list[str]], mean_mag1_template: np.ndarray, brain_mask: np.ndarray)`
    - `n4_correct_magnitude(mag_nii: nib.Nifti1Image) -> ants.ANTsImage`
    - `select_medoid_index(mag_images: list[nib.Nifti1Image]) -> int`
    - `build_oversampled_grid(ref_affine: np.ndarray, aligned_bounds_mm: tuple[np.ndarray, np.ndarray], voxel_size: float, pad_voxels: int = 2) -> tuple[np.ndarray, tuple[int, int, int]]`
    - `build_unbiased_template_and_register(run_ids: list[str], mag1_images: list[nib.Nifti1Image], work_dir: Path, voxel_size: float = 1.0, reference_path: Path | None = None, random_seed: int = 42) -> TemplateRegistrationResult`
    - `resample_nifti_to_grid(img: nib.Nifti1Image, target_grid_path: Path, transformlist: list[str], interpolator: str = "linear") -> np.ndarray`

- [ ] **Step 1: Write failing tests in `tests/test_registration.py`**

```python
def test_unbiased_rigid_registration_recovers_shifted_and_rotated_volumes(tmp_path):
    # Create 4 synthetic 3D brain-like ellipsoids with internal anatomical landmarks
    # at native 2.0x2.0x3.5 mm resolution, each shifted by +-4 mm and rotated by +-4 deg
    run_ids, mags = make_shifted_synthetic_magnitudes(n_runs=4, native_vox=(2.0, 2.0, 3.5))
    res = build_unbiased_template_and_register(run_ids, mags, work_dir=tmp_path, voxel_size=1.5)
    assert np.allclose(nib.affines.voxel_sizes(res.target_affine), [1.5, 1.5, 1.5], atol=1e-4)
    assert res.brain_mask.shape == res.target_shape
    assert res.brain_mask.sum() > 100
    assert set(res.transforms.keys()) == set(run_ids)
    # Resampled volumes should correlate highly (> 0.95) with template inside mask
    for rid, mag in zip(run_ids, mags):
        warped = resample_nifti_to_grid(mag, res.target_grid_path, res.transforms[rid])
        corr = np.corrcoef(warped[res.brain_mask], res.mean_mag1_template[res.brain_mask])[0, 1]
        assert corr > 0.95

def test_reference_4d_image_sets_exact_grid_and_registers_pose(tmp_path):
    run_ids, mags = make_shifted_synthetic_magnitudes(n_runs=3, native_vox=(2.0, 2.0, 3.5))
    # Build a shifted 4D reference at 1.8 mm iso (simulating a BOLD image in a different session pose)
    ref_path, ref_affine, ref_shape_3d = make_4d_shifted_reference(tmp_path, vox=1.8, shift_mm=(3.0, -2.0, 4.0))
    res = build_unbiased_template_and_register(run_ids, mags, work_dir=tmp_path, reference_path=ref_path)
    assert res.target_shape == ref_shape_3d
    assert np.allclose(res.target_affine, ref_affine, atol=1e-4)
    # Template should align with reference brain mask (high Dice > 0.85)
    ref_3d = nib.load(ref_path).get_fdata().mean(axis=3)
    ref_mask = compute_foreground_mask(ref_3d)
    dice = 2.0 * np.logical_and(res.brain_mask, ref_mask).sum() / (res.brain_mask.sum() + ref_mask.sum())
    assert dice > 0.85
```

- [ ] **Step 2: Run failing tests**
  - Run: `uv run pytest tests/test_registration.py -v`
  - Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `src/meanfieldmap/registration.py`**
  - Keep a helper converting `nib.Nifti1Image` ↔ `ants.ANTsImage` cleanly via temp files in `work_dir` (guarantees exact RAS↔LPS ITK/NIfTI affine consistency without axis-flip bugs!).
  - `n4_correct_magnitude(mag_nii)`: compute foreground mask via `compute_foreground_mask`, run `ants.n4_bias_field_correction(ants_img, mask=ants_mask)`.
  - `select_medoid_index(mag_images)`: compute physical RAS center-of-mass of each run's foreground mask and pick the index minimizing Euclidean distance to the coordinate-wise median center-of-mass.
  - **Pass 1 & SE(3) pose recentering**:
    - Register each N4-corrected `magnitude1` to the medoid image using `ants.registration(fixed=medoid, moving=n4_k, type_of_transform="Rigid", random_seed=random_seed)`.
    - Read each ITK rigid transform's 3×3 rotation matrix $R_k$ and translation $t_k$ (`ants.read_transform`), compute the mean rotation via SVD projection (`U, _, Vt = svd(sum(R_k)); R_mean = U @ Vt` with $\det=+1$) and mean translation, and apply the inverse mean rigid transform to the medoid's orientation/origin so the template grid sits at the mean head pose.
    - Compute the union physical bounding box of all Pass-1 aligned runs in the recentered frame and call `build_oversampled_grid(..., voxel_size=voxel_size, pad_voxels=2)` to save `pass1_grid.nii.gz`.
    - Resample all N4 images onto `pass1_grid.nii.gz` and average to create `pass1_template`.
  - **Pass 2**:
    - Rigidly register each native N4 `magnitude1` to `pass1_template` to get `T_k_tpl` (list of transform file paths saved in `work_dir`).
    - Resample normalized `magnitude1` images to `pass1_grid` to compute the Pass-2 mean `magnitude1` template.
  - **Optional `--reference`**:
    - If `reference_path` is provided, load via `nibabel`; if 4D, compute temporal mean across axis 3 and save as 3D reference NIfTI in `work_dir`.
    - Rigidly register Pass-2 mean N4 template to the 3D reference using `ants.registration(fixed=ref_3d, moving=pass2_n4_mean, type_of_transform="Rigid", random_seed=random_seed)` yielding `T_tpl2ref`.
    - Set `target_grid_path = ref_3d_path`, `target_affine`, `target_shape`, and compose transform chains `transforms[rid] = [T_tpl2ref, T_k_tpl]` (ITK applies transform lists right-to-left: `T_k_tpl` first, then `T_tpl2ref`, verified in `test_reference_4d_image_sets_exact_grid_and_registers_pose`!).
    - Recompute `mean_mag1_template` on `target_grid_path` and compute consensus `brain_mask = compute_foreground_mask(mean_mag1_template)`.
  - Expose helper `resample_nifti_to_grid(img: nib.Nifti1Image, target_grid_path: Path, transformlist: list[str], interpolator: str = "linear") -> np.ndarray` for Task 4.

- [ ] **Step 4: Run tests and verify pass**
  - Run: `uv run pytest tests/test_registration.py -v`
  - Expected: PASS.

- [ ] **Step 5: Commit**
  - `git add src/meanfieldmap/registration.py tests/test_registration.py`
  - `git commit -m "feat: add unbiased rigid-body template registration, oversampled grid, and reference alignment"`

---

### Task 4: Wrap-Free Complex Averaging and Dual-Criterion Outlier Detection

**Files:**
- Create: `src/meanfieldmap/averaging.py`
- Create: `src/meanfieldmap/outliers.py`
- Create: `tests/test_averaging_outliers.py`

**Interfaces:**
- Consumes: `src/meanfieldmap/models.py`, `src/meanfieldmap/registration.py:resample_nifti_to_grid`
- Produces:
  - `src/meanfieldmap/averaging.py`:
    - `ResampledRunCache` (lightweight disk-backed or in-memory handle storing/streaming resampled `mag1`, optional `mag2`, complex `(real, imag)`, and `valid_fov` on the target grid to keep RAM bounded)
    - `AveragingResult(mean_mag1: np.ndarray, mean_mag2: np.ndarray | None, mean_phase_rad: np.ndarray, coverage_weight: np.ndarray, valid_mask: np.ndarray, mag2_omitted_reason: str | None)`
    - `resample_runs_complex(runs: list[FieldmapRun], norm_mag1: list[np.ndarray], norm_mag2: list[np.ndarray | None], phase_rad: list[np.ndarray], target_grid_path: Path, transforms: dict[str, list[str]], work_dir: Path) -> ResampledRunCache`
    - `align_global_phase_offsets(cache: ResampledRunCache, brain_mask: np.ndarray, active_ids: list[str] | None = None) -> dict[str, float]` (returns per-run $\theta_k$ in radians, using 2-pass leave-one-out refinement)
    - `compute_final_averages(cache: ResampledRunCache, inlier_ids: list[str], phase_offsets: dict[str, float], min_coverage_fraction: float = 0.0) -> AveragingResult`
  - `src/meanfieldmap/outliers.py`:
    - `detect_outliers(runs: list[FieldmapRun], cache: ResampledRunCache, brain_mask: np.ndarray, phase_z_thresh: float = 3.5, mag_z_thresh: float = 3.5, min_mag_corr: float = 0.70, min_fov_overlap: float = 0.80, disable_filter: bool = False, min_inliers: int = 2) -> tuple[list[RunMetrics], dict[str, float]]` (returns per-run `RunMetrics` and final refined `phase_offsets` over inliers)

- [ ] **Step 1: Write failing tests in `tests/test_averaging_outliers.py`**

```python
def test_complex_averaging_preserves_phase_across_pi_wrap_and_random_offsets(tmp_path):
    # True linear phase ramp spanning [-1.8*pi, +1.8*pi] wrapped into [-pi, pi)
    # Create 6 runs with arbitrary constant global offsets theta_k in [-pi, pi) and small Gaussian noise
    # Assert complex average matches true wrapped phase (up to one global constant) with circular RMSE < 0.05 rad
    ...

def test_outlier_detection_flags_phase_corrupted_mag_corrupted_and_clipped_fov_runs(tmp_path):
    # 8 clean runs + 1 phase-corrupted run + 1 magnitude-corrupted run + 1 clipped-FOV run (fov_overlap < 0.7)
    metrics, offsets = detect_outliers(runs, cache, brain_mask)
    by_id = {m.run_id: m for m in metrics}
    assert by_id["bad_phase"].status == "outlier" and "phase" in by_id["bad_phase"].reason
    assert by_id["bad_mag"].status == "outlier" and "mag" in by_id["bad_mag"].reason
    assert by_id["bad_fov"].status == "outlier" and "fov" in by_id["bad_fov"].reason
    assert sum(m.status == "included" for m in metrics) == 8

def test_zero_mad_near_identical_runs_produces_no_false_outliers(tmp_path):
    # 6 identical runs with tiny 1e-6 numerical differences -> MAD ~ 0 -> 0 outliers flagged
    metrics, _ = detect_outliers(runs, cache, brain_mask)
    assert all(m.status == "included" for m in metrics)
    assert all(np.isfinite(m.mag_z) and np.isfinite(m.phase_z) for m in metrics)

def test_shared_support_mask_and_partial_magnitude2_among_inliers(tmp_path, caplog):
    # 3 inliers where only 2 have magnitude2, and shifted slab FOV edges
    avg = compute_final_averages(cache, inlier_ids, offsets, min_coverage_fraction=0.5)
    assert avg.mean_mag2 is None
    assert avg.mag2_omitted_reason is not None
    assert np.all(avg.mean_mag1[~avg.valid_mask] == 0.0)
    assert np.all(avg.mean_phase_rad[~avg.valid_mask] == 0.0)
    assert np.array_equal(avg.valid_mask, avg.coverage_weight >= max(0.5, 0.5 * len(inlier_ids)))
```

- [ ] **Step 2: Run failing tests**
  - Run: `uv run pytest tests/test_averaging_outliers.py -v`
  - Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `src/meanfieldmap/averaging.py`**
  - `resample_runs_complex(...)`: for each run $k$, build native $R_k = M_k \cos\phi_k$, $I_k = M_k \sin\phi_k$, and $V_k \equiv 1$ (float32); resample `mag1` (linear, clamped $\ge 0$), optional `mag2` (linear, clamped $\ge 0$), $R_k, I_k, V_k$ (linear) via `resample_nifti_to_grid`; save each run's resampled float32 arrays as compact `.npz` / `.npy` files in `work_dir / "resampled"` so 40+ runs at `1.0 mm` stream cleanly with bounded RAM.
  - `align_global_phase_offsets(cache, brain_mask, active_ids=None)`:
    - Pick initial reference run as the active run with highest `mag1` correlation to the active mean `mag1` inside `brain_mask`.
    - Pass 1: compute $\theta_k = \operatorname{atan2}(\sum_{B_k} \operatorname{Im}(C_{\text{ref}}^* \tilde{C}_k), \sum_{B_k} \operatorname{Re}(C_{\text{ref}}^* \tilde{C}_k))$ where $B_k = B \cap (V_k > 0.99)$.
    - Accumulate $S = \sum_{k \in \text{active}} \tilde{C}_k e^{-i\theta_k}$, then Pass 2: recompute $\theta_k$ against leave-one-out $S_{-k} = S - \tilde{C}_k e^{-i\theta_k}$.
  - `compute_final_averages(cache, inlier_ids, phase_offsets, min_coverage_fraction=0.0)`:
    - Stream over `inlier_ids`, accumulating `sum_mag1`, `sum_mag2` (only if every inlier has `mag2`; else set `mag2_omitted_reason` and log warning), `sum_real`, `sum_imag` (after rotating by $e^{-i\theta_k}$), and `coverage_weight = sum(V_k)`.
    - Compute shared `valid_mask = coverage_weight >= max(0.5, min_coverage_fraction * len(inlier_ids))`.
    - Compute `mean_mag1 = np.where(valid_mask, sum_mag1 / np.maximum(coverage_weight, 1e-6), 0.0)` (same for `mean_mag2`) and `mean_phase_rad = np.where(valid_mask, np.arctan2(sum_imag, sum_real), 0.0)`.

- [ ] **Step 4: Implement `src/meanfieldmap/outliers.py`**
  - Implement helper `_modified_z_scores(values: np.ndarray, floor: float = 1e-3) -> np.ndarray` using `med = np.median(values)` and `mad_s = max(1.4826 * np.median(np.abs(values - med)), floor)`.
  - Implement `detect_outliers(...)`:
    - Helper `_evaluate_pass(active_ids)`: calls `align_global_phase_offsets(cache, brain_mask, active_ids)`, accumulates total `sum_mag1`, `sum_v`, `sum_real`, `sum_imag` over `active_ids`, then for EVERY run $k$ computes `fov_overlap`, leave-one-out `mag_corr` (subtracting $k$ if $k \in \text{active\_ids}$), and magnitude-weighted leave-one-out circular `phase_rmse_rad` inside $B_k$.
    - Pass 1 over all runs → compute `mag_z` and `phase_z` over active runs → flag outliers (`phase_z > phase_z_thresh`, `mag_z < -mag_z_thresh`, `mag_corr < min_mag_corr`, `fov_overlap < min_fov_overlap`).
    - If `not disable_filter` and Pass 1 flagged any runs (with `>= min_inliers` surviving), run Pass 2 evaluating all runs against the Pass-1 survivors' consensus and recomputing z-scores on the Pass-1 survivors (so severe outliers cannot mask secondary outliers or skew borderline runs).
    - If `disable_filter`, mark all runs `"included"` with `reason=""` while keeping computed metrics.
    - Enforce `len(inliers) >= min_inliers` (raise `RuntimeError` mentioning the QC metrics if violated).
    - Return `(metrics, refined_offsets)`.

- [ ] **Step 5: Run tests and verify pass**
  - Run: `uv run pytest tests/test_averaging_outliers.py -v`
  - Expected: PASS.

- [ ] **Step 6: Commit**
  - `git add src/meanfieldmap/averaging.py src/meanfieldmap/outliers.py tests/test_averaging_outliers.py`
  - `git commit -m "feat: add complex-domain resampling/averaging and 2-pass robust outlier detection"`

---

### Task 5: BIDS Output Writer, Companion `bids_filter.json`, and `sdcflows` Verification

**Files:**
- Create: `src/meanfieldmap/bids_io.py`
- Create: `tests/test_bids_io.py`

**Interfaces:**
- Consumes: `src/meanfieldmap/models.py`, `src/meanfieldmap/phase.py:radians_to_phasediff_image`, `src/meanfieldmap/averaging.py:AveragingResult`, `sdcflows.utils.wrangler.find_estimators`
- Produces:
  - `src/meanfieldmap/bids_io.py`:
    - `write_bids_session(output_dir: Path, subject: str, session_label: str, avg: AveragingResult, target_affine: np.ndarray, discovery: DiscoveryResult, overwrite: bool = False) -> dict[str, Path]`
    - `write_bids_filter(qc_dir: Path, subject: str, session_label: str) -> Path`
    - `write_derivatives_description(derivatives_root: Path) -> Path`
    - `verify_with_sdcflows(bids_dir: Path, output_dir: Path, subject: str, session_label: str, bids_filter_path: Path, expected_intended_for: list[str]) -> bool`

- [ ] **Step 1: Write failing tests in `tests/test_bids_io.py`**

```python
def test_write_bids_session_and_sdcflows_verification_sparse_overlay(tmp_path):
    bids_dir = make_synthetic_bids(tmp_path / "bids")
    out_dir = tmp_path / "out_overlay"
    # Write into sparse overlay (output_dir != bids_dir)
    written = write_bids_session(out_dir, "01", "meanfmap", avg, affine, discovery, overwrite=False)
    assert not (out_dir / "dataset_description.json").exists()
    assert (out_dir / "sub-01" / "ses-meanfmap" / "fmap" / "sub-01_ses-meanfmap_phasediff.nii.gz").exists()
    pd_meta = json.loads(written["phasediff_json"].read_text())
    assert pd_meta["EchoTime1"] == discovery.echo_time1
    assert pd_meta["EchoTime2"] == discovery.echo_time2
    assert pd_meta["IntendedFor"] == discovery.intended_for

    qc_dir = out_dir / "derivatives" / "meanfieldmap" / "sub-01"
    filter_path = write_bids_filter(qc_dir, "01", "meanfmap")
    assert json.loads(filter_path.read_text()) == {"fmap": {"datatype": "fmap", "session": "meanfmap"}}
    assert verify_with_sdcflows(bids_dir, out_dir, "01", "meanfmap", filter_path, discovery.intended_for) is True

def test_overwrite_guard_and_clean_replacement_and_sessions_tsv_untouched(tmp_path, caplog):
    bids_dir = make_synthetic_bids(tmp_path / "bids")
    sessions_tsv = bids_dir / "sub-01" / "sub-01_sessions.tsv"
    original_tsv = "session_id\nses-01\nses-02\n"
    sessions_tsv.write_text(original_tsv)

    write_bids_session(bids_dir, "01", "meanfmap", avg_with_mag2, affine, discovery, overwrite=False)
    assert sessions_tsv.read_text() == original_tsv
    assert "sessions.tsv" in caplog.text

    with pytest.raises(FileExistsError):
        write_bids_session(bids_dir, "01", "meanfmap", avg_without_mag2, affine, discovery, overwrite=False)

    write_bids_session(bids_dir, "01", "meanfmap", avg_without_mag2, affine, discovery, overwrite=True)
    # Stale magnitude2 from previous write must be removed
    assert not (bids_dir / "sub-01" / "ses-meanfmap" / "fmap" / "sub-01_ses-meanfmap_magnitude2.nii.gz").exists()
```

- [ ] **Step 2: Run failing tests**
  - Run: `uv run pytest tests/test_bids_io.py -v`
  - Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `src/meanfieldmap/bids_io.py`**
  - `write_bids_session(...)`:
    - Check if `<output_dir>/sub-<subject>/ses-<session_label>/fmap` exists: if so and `not overwrite`, raise `FileExistsError`; if `overwrite`, clear `ses-<session_label>/fmap` cleanly before writing so no stale files remain.
    - Check if `<output_dir>/sub-<subject>/sub-<subject>_sessions.tsv` exists; if so, do NOT touch it and log a clear warning.
    - Write `phasediff.nii.gz` via `radians_to_phasediff_image(avg.mean_phase_rad, target_affine, avg.valid_mask)`.
    - Write `magnitude1.nii.gz` (and `magnitude2.nii.gz` when `avg.mean_mag2 is not None`) as `float32` NIfTI with `qform`/`sform` set to `target_affine`.
    - Build strictly BIDS-valid JSON sidecars: extract shared standard scanner keys (`Modality`, `MagneticFieldStrength`, `ImagingFrequency`, `Manufacturer`, `ManufacturersModelName`, `ReceiveCoilName`, `PhaseEncodingDirection`, `MRAcquisitionType`, `PulseSequenceDetails`, `ScanningSequence`, `SequenceVariant`, `FlipAngle`, `RepetitionTime`, `PatientPosition`) whose values agree across inlier runs, plus `EchoTime1`, `EchoTime2`, `IntendedFor` on `phasediff.json` and `EchoTime` on `magnitude1.json`/`magnitude2.json`.
  - `write_bids_filter(...)`: write `{"fmap": {"datatype": "fmap", "session": session_label}}` to `qc_dir / f"sub-{subject}_ses-{session_label}_bids_filter.json"`.
  - `write_derivatives_description(derivatives_root)`: write valid BIDS-derivative `dataset_description.json` (`Name`, `BIDSVersion: "1.9.0"`, `DatasetType: "derivative"`, `GeneratedBy: [{"Name": "meanfieldmap", "Version": __version__}]`).
  - `verify_with_sdcflows(...)`:
    - If `output_dir.resolve() == bids_dir.resolve()`, run `BIDSLayout(bids_dir, validate=False, derivatives=False)` directly; otherwise build an ephemeral `tempfile.TemporaryDirectory()` symlink overlay containing `dataset_description.json`, symlinks to `bids_dir/sub-<subject>/ses-*` (excluding `ses-<session_label>`), and symlink to `output_dir/sub-<subject>/ses-<session_label>`.
    - Load `bids_filter` JSON and invoke `sdcflows.utils.wrangler.find_estimators(layout, subject=subject, bids_filters=bids_filter, fmapless=False)` (inspect exact `find_estimators` parameter name via `inspect.signature` before finalizing!).
    - Assert exactly 1 estimator of type `PHASEDIFF` from `ses-<session_label>` is returned (and when `expected_intended_for` is non-empty, verify its `bids_id` / target matching covers `expected_intended_for`). Return `True` on success, raising a descriptive `RuntimeError` on mismatch.

- [ ] **Step 4: Run tests and verify pass**
  - Run: `uv run pytest tests/test_bids_io.py -v`
  - Expected: PASS.

- [ ] **Step 5: Commit**
  - `git add src/meanfieldmap/bids_io.py tests/test_bids_io.py`
  - `git commit -m "feat: add BIDS session writer, bids_filter.json, and sdcflows find_estimators verification"`

---

### Task 6: QC Metrics TSV, Multi-Panel QC Figure, and Self-Contained HTML Derivative Report

**Files:**
- Create: `src/meanfieldmap/qc.py`
- Create: `tests/test_qc.py`

**Interfaces:**
- Consumes: `src/meanfieldmap/models.py`, `src/meanfieldmap/averaging.py:AveragingResult`, `src/meanfieldmap/averaging.py:ResampledRunCache`
- Produces:
  - `src/meanfieldmap/qc.py`:
    - `write_qc_metrics_tsv(qc_dir: Path, subject: str, session_label: str, metrics: list[RunMetrics]) -> Path`
    - `generate_qc_figures(qc_dir: Path, subject: str, session_label: str, avg: AveragingResult, brain_mask: np.ndarray, metrics: list[RunMetrics], cache: ResampledRunCache, phase_offsets: dict[str, float], phase_z_thresh: float, mag_z_thresh: float, min_mag_corr: float, min_fov_overlap: float) -> tuple[Path, Path]`
    - `generate_html_report(report_path: Path, subject: str, session_label: str, config: PipelineConfig, discovery: DiscoveryResult, avg: AveragingResult, target_shape: tuple[int, int, int], target_voxel_sizes: tuple[float, float, float], native_shape: tuple[int, int, int], native_voxel_sizes: tuple[float, float, float], metrics: list[RunMetrics], qc_figure_path: Path, montage_figure_path: Path, bids_filter_path: Path, sdcflows_verified: bool | None) -> Path`

- [ ] **Step 1: Write failing tests in `tests/test_qc.py`**

```python
def test_qc_tsv_figure_and_self_contained_html_report(tmp_path):
    qc_dir = tmp_path / "derivatives" / "meanfieldmap" / "sub-01"
    tsv_path = write_qc_metrics_tsv(qc_dir, "01", "meanfmap", sample_metrics)
    header = tsv_path.read_text().splitlines()[0].split("\t")
    assert header == [
        "session", "run", "filename", "delta_te_s", "mag_corr", "mag_z",
        "phase_rmse_rad", "phase_z", "global_phase_offset_rad",
        "fov_overlap", "status", "reason",
    ]

    fig_path, montage_path = generate_qc_figures(qc_dir, "01", "meanfmap", avg, brain_mask, sample_metrics, cache, offsets, 3.5, 3.5, 0.70, 0.80)
    assert fig_path.exists() and fig_path.stat().st_size > 1000
    assert montage_path.exists() and montage_path.stat().st_size > 1000

    report_path = tmp_path / "derivatives" / "meanfieldmap" / "sub-01_ses-meanfmap_report.html"
    generate_html_report(report_path, ...)
    html = report_path.read_text()
    assert "data:image/png;base64," in html
    assert "sub-01" in html and "ses-meanfmap" in html
    assert "--bids-filter-file" in html
    assert "outlier" in html.lower()
    assert "DRY RUN" not in html  # when dry_run=False
```

- [ ] **Step 2: Run failing tests**
  - Run: `uv run pytest tests/test_qc.py -v`
  - Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `src/meanfieldmap/qc.py`**
  - Use `matplotlib.use("Agg")` safely (headless rendering on macOS/Linux).
  - `write_qc_metrics_tsv(...)`: write tab-separated file with the exact 12 spec columns in §5.6.
  - `generate_qc_figures(...)`:
    - Save `sub-<id>_ses-<session>_desc-qc_report.png`:
      - Row 1: Orthogonal mid-brain slices (sagittal, coronal, axial) of final mean `magnitude1` with consensus brain mask contour overlay.
      - Row 2: Orthogonal mid-brain slices of final mean `phasediff` (cyclic `twilight`/`hsv` colormap in $[-\pi, \pi]$) and inlier coverage count map $W(x)$ (with colorbar).
      - Row 3: 3 diagnostic plots (`phase_rmse_rad`, `mag_corr`, `fov_overlap`) across runs with dashed threshold lines and red markers/labels for rejected runs.
    - Also generate a clean per-run axial thumbnail montage PNG (aligned `phasediff` and `magnitude1` slices for every run, bordered in green for `included` and red for `outlier`/`excluded`) for embedding in the HTML report.
  - `generate_html_report(...)`:
    - Build a clean, self-contained HTML5 document (inline CSS, base64-encoded PNGs — zero external JS/CSS CDN links so it opens offline in any browser!) containing all 5 spec sections from §5.6:
      1. Run summary header (including prominent `DRY RUN` badge when `config.dry_run=True`, discovered/included/outlier/excluded counts, native vs. target grid/voxel sizes, `EchoTime1`/`EchoTime2`/$\Delta\text{TE}$, `sdcflows` verification status).
      2. Final mean fieldmap orthogonal views + coverage map.
      3. Outlier diagnostics plots + styled per-run metrics table highlighting outlier/excluded rows.
      4. Per-run aligned thumbnail montage.
      5. Copy-pasteable `fmriprep ... --bids-filter-file <path>` invocation snippet.

- [ ] **Step 4: Run tests and verify pass**
  - Run: `uv run pytest tests/test_qc.py -v`
  - Expected: PASS.

- [ ] **Step 5: Commit**
  - `git add src/meanfieldmap/qc.py tests/test_qc.py`
  - `git commit -m "feat: add QC TSV, diagnostic figures, and self-contained HTML derivative report"`

---

### Task 7: Pipeline Orchestrator, CLI Entry Point, End-to-End Tests, and Real-Data NSD `sub-07` Verification

**Files:**
- Create: `src/meanfieldmap/pipeline.py`
- Create: `src/meanfieldmap/cli.py`
- Create: `README.md`
- Create: `tests/test_cli_pipeline.py`

**Interfaces:**
- Consumes: all modules from Tasks 1–6 (`models`, `discovery`, `phase`, `registration`, `averaging`, `outliers`, `bids_io`, `qc`)
- Produces:
  - `src/meanfieldmap/pipeline.py`:
    - `run_pipeline(config: PipelineConfig) -> PipelineResult`
  - `src/meanfieldmap/cli.py`:
    - `build_parser() -> argparse.ArgumentParser`
    - `main(argv: list[str] | None = None) -> int`

- [ ] **Step 1: Write failing tests in `tests/test_cli_pipeline.py`**

```python
def test_cli_end_to_end_sparse_overlay_with_injected_outlier(tmp_path):
    bids_dir = make_synthetic_bids(tmp_path / "bids", n_sessions=4, inject_phase_outlier_session="04")
    out_dir = tmp_path / "out"
    rc = main([
        str(bids_dir),
        "--participant-label", "sub-01",
        "--output-dir", str(out_dir),
        "--session-label", "ses-meanfmap",
        "--voxel-size", "2.0",
    ])
    assert rc == 0
    assert (out_dir / "sub-01" / "ses-meanfmap" / "fmap" / "sub-01_ses-meanfmap_phasediff.nii.gz").exists()
    assert (out_dir / "derivatives" / "meanfieldmap" / "dataset_description.json").exists()
    assert (out_dir / "derivatives" / "meanfieldmap" / "sub-01_ses-meanfmap_report.html").exists()
    assert (out_dir / "derivatives" / "meanfieldmap" / "sub-01" / "sub-01_ses-meanfmap_bids_filter.json").exists()
    tsv = (out_dir / "derivatives" / "meanfieldmap" / "sub-01" / "sub-01_ses-meanfmap_desc-qc_metrics.tsv").read_text()
    assert "outlier" in tsv

def test_cli_dry_run_writes_qc_and_html_but_no_bids_session(tmp_path):
    bids_dir = make_synthetic_bids(tmp_path / "bids", n_sessions=3)
    out_dir = tmp_path / "out_dry"
    rc = main([str(bids_dir), "-p", "01", "-o", str(out_dir), "--voxel-size", "2.0", "--dry-run"])
    assert rc == 0
    assert not (out_dir / "sub-01" / "ses-meanfmap").exists()
    html = (out_dir / "derivatives" / "meanfieldmap" / "sub-01_ses-meanfmap_report.html").read_text()
    assert "DRY RUN" in html

def test_cli_mutually_exclusive_voxel_size_and_reference(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main([str(tmp_path), "-p", "01", "--voxel-size", "1.0", "--reference", str(tmp_path / "ref.nii.gz")])
    assert exc.value.code != 0
```

- [ ] **Step 2: Run failing tests**
  - Run: `uv run pytest tests/test_cli_pipeline.py -v`
  - Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `src/meanfieldmap/pipeline.py` and `src/meanfieldmap/cli.py`**
  - In `pipeline.py`:
    - If `config.threads` is set, set `os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(config.threads)`.
    - Fail fast before heavy compute if `not config.dry_run` and target `ses-<session_label>/fmap` already exists without `config.overwrite`.
    - Run `discover_subject_data` → `phasediff_to_radians` & `normalize_magnitudes` → `build_unbiased_template_and_register` (in a `tempfile.TemporaryDirectory()` working dir) → `resample_runs_complex` → `detect_outliers` → `compute_final_averages`.
    - Append manually excluded runs from `discovery.excluded_runs` into the final `metrics` list with `status="excluded"`, `reason="manual_exclude"` (with `NaN` numeric metrics).
    - Determine default derivative paths:
      - `derivatives_root = output_dir / "derivatives" / "meanfieldmap"`
      - `qc_dir = config.qc_dir or (derivatives_root / f"sub-{subject}")`
      - `report_path = (config.qc_dir / f"sub-{subject}_ses-{session_label}_report.html") if config.qc_dir else (derivatives_root / f"sub-{subject}_ses-{session_label}_report.html")`
    - Always write `dataset_description.json` (when using default derivatives root), `bids_filter.json`, QC TSV, QC PNGs, and HTML report.
    - When `not config.dry_run`, call `write_bids_session(...)` and `verify_with_sdcflows(...)`.
    - Return `PipelineResult`.
  - In `cli.py`:
    - Implement `build_parser()` with every CLI option from Spec §6, making `--voxel-size` and `--reference` mutually exclusive, normalizing `--participant-label` and `--session-label`, and configuring clean `logging`.
    - Implement `main(argv=None) -> int`.
  - Create concise `README.md` with installation (`uv sync`), usage examples, and fMRIPrep `--bids-filter-file` instructions.

- [ ] **Step 4: Run full test suite**
  - Run: `uv run pytest -v`
  - Expected: PASS (all unit + end-to-end tests green).

- [ ] **Step 5: Non-destructive real-data integration validation on `/Volumes/extdata1/NSD/BIDS/sub-07`**
  - Run: `uv run meanfieldmap /Volumes/extdata1/NSD/BIDS --participant-label 07 --output-dir /tmp/meanfieldmap_nsd_sub07_test --voxel-size 1.0 --overwrite`
  - Verify:
    - Exit code `0`, 39 input runs discovered across `ses-nsd10`..`ses-nsd19`.
    - Output `sub-07_ses-meanfmap_phasediff.nii.gz`, `magnitude1.nii.gz`, `magnitude2.nii.gz` exist at `1.0 × 1.0 × 1.0 mm` isotropic.
    - `IntendedFor` contains all 120 BOLD runs.
    - `sdcflows.utils.wrangler.find_estimators` verification passed.
    - `derivatives/meanfieldmap/sub-07_ses-meanfmap_report.html` and `desc-qc_metrics.tsv` are generated and visually/numerically inspected.
    - `/Volumes/extdata1/NSD/BIDS/sub-07` was NOT modified (`ls /Volumes/extdata1/NSD/BIDS/sub-07` shows no `ses-meanfmap`).

- [ ] **Step 6: Commit**
  - `git add src/meanfieldmap/pipeline.py src/meanfieldmap/cli.py README.md tests/test_cli_pipeline.py`
  - `git commit -m "feat: add pipeline orchestrator, CLI entry point, README, and end-to-end tests"`

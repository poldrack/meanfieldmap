"""BIDS discovery, entity pairing, filtering, and Delta TE validation."""

from __future__ import annotations

from collections import Counter
import logging
import math
from pathlib import Path
import re
from typing import Any

from bids import BIDSLayout, BIDSLayoutIndexer
from bids.layout.models import BIDSFile
from bids.layout.validation import DEFAULT_LOCATIONS_TO_IGNORE

from meanfieldmap.models import DiscoveryResult, FieldmapRun, normalize_entity_label

logger = logging.getLogger(__name__)

_DISTINGUISHING_ENTITIES = ("subject", "session", "task", "acq", "ce", "rec", "dir", "run")
_FMAP_COMPANION_SUFFIXES = {"phasediff", "magnitude1", "magnitude2"}


def _sibling_json_path(nii_path: Path) -> Path:
    name = nii_path.name
    if name.endswith(".nii.gz"):
        stem = name[: -len(".nii.gz")]
    elif name.endswith(".nii"):
        stem = name[: -len(".nii")]
    else:
        stem = nii_path.stem
    return nii_path.with_name(f"{stem}.json")


def _build_run_id(phasediff_path: Path, subject: str) -> str:
    name = phasediff_path.name
    for ext in (".nii.gz", ".nii"):
        if name.endswith(ext):
            name = name[: -len(ext)]
            break
    sub_prefix = f"sub-{subject}_"
    if name.startswith(sub_prefix):
        name = name[len(sub_prefix) :]
    if name.endswith("_phasediff"):
        name = name[: -len("_phasediff")]
    return name or phasediff_path.stem


def _match_sibling_fmap(
    phasediff_file: BIDSFile,
    candidates: list[BIDSFile],
) -> BIDSFile | None:
    pd_path = Path(phasediff_file.path)
    pd_entities = phasediff_file.entities
    matches = [
        cand
        for cand in candidates
        if Path(cand.path).parent == pd_path.parent
        and all(cand.entities.get(ent) == pd_entities.get(ent) for ent in _DISTINGUISHING_ENTITIES)
    ]
    if not matches:
        return None
    matches.sort(key=lambda f: str(f.path))
    return matches[0]


def _get_file_metadata(bids_file: BIDSFile) -> tuple[Path, dict[str, Any]]:
    nii_path = Path(bids_file.path)
    json_path = _sibling_json_path(nii_path)
    if not json_path.exists():
        assoc_jsons = sorted(
            (Path(assoc.path) for assoc in bids_file.get_associations() if str(assoc.path).endswith(".json")),
            key=str,
        )
        if assoc_jsons:
            json_path = assoc_jsons[0]
    meta = dict(bids_file.get_metadata() or {})
    return json_path, meta


def _create_subject_layout(bids_dir: Path, subject: str) -> BIDSLayout:
    """Create a BIDSLayout indexing only the requested subject (and root metadata)."""
    # Anchor sibling sub-* ignores and preserve pybids defaults (code/models/sourcedata/stimuli).
    ignore_patterns = [
        *DEFAULT_LOCATIONS_TO_IGNORE,
        *(
            re.compile(rf"^/{re.escape(p.name)}(?:/|$)")
            for p in bids_dir.iterdir()
            if p.is_dir() and p.name.startswith("sub-") and p.name != f"sub-{subject}"
        ),
    ]
    indexer = BIDSLayoutIndexer(validate=False, ignore=ignore_patterns)
    layout = BIDSLayout(bids_dir, validate=False, derivatives=False, indexer=indexer)
    if subject not in layout.get_subjects():
        raise ValueError(f"Subject 'sub-{subject}' was not indexed in BIDS root: {bids_dir}")
    return layout


def _parse_phasediff_run(
    pd_file: BIDSFile,
    subject: str,
    mag1_files: list[BIDSFile],
    mag2_files: list[BIDSFile],
) -> FieldmapRun | None:
    """Resolve one phasediff file and its sibling magnitude images into a FieldmapRun."""
    pd_path = Path(pd_file.path)
    pd_json_path, pd_meta = _get_file_metadata(pd_file)

    if "EchoTime1" not in pd_meta or "EchoTime2" not in pd_meta:
        logger.warning("Skipping phasediff missing EchoTime1/EchoTime2 metadata: %s", pd_path)
        return None

    raw_te1 = pd_meta["EchoTime1"]
    raw_te2 = pd_meta["EchoTime2"]
    if isinstance(raw_te1, bool) or isinstance(raw_te2, bool):
        logger.warning("Skipping phasediff with non-numeric EchoTime1/EchoTime2 metadata: %s", pd_path)
        return None
    try:
        echo_time1 = float(raw_te1)
        echo_time2 = float(raw_te2)
    except (TypeError, ValueError):
        logger.warning("Skipping phasediff with non-numeric EchoTime1/EchoTime2 metadata: %s", pd_path)
        return None

    if not (math.isfinite(echo_time1) and math.isfinite(echo_time2)):
        logger.warning("Skipping phasediff with non-finite EchoTime1/EchoTime2 metadata: %s", pd_path)
        return None

    delta_te = echo_time2 - echo_time1
    if not math.isfinite(delta_te) or delta_te <= 0.0:
        logger.warning(
            "Skipping phasediff with non-positive Delta TE (%.6f s): %s",
            delta_te,
            pd_path,
        )
        return None

    mag1_file = _match_sibling_fmap(pd_file, mag1_files)
    if mag1_file is None:
        logger.warning("Skipping phasediff with no matching magnitude1 image: %s", pd_path)
        return None
    mag1_json_path, mag1_meta = _get_file_metadata(mag1_file)

    mag2_file = _match_sibling_fmap(pd_file, mag2_files)
    if mag2_file is not None:
        mag2_path: Path | None = Path(mag2_file.path)
        mag2_json_path, mag2_meta = _get_file_metadata(mag2_file)
    else:
        mag2_path = None
        mag2_json_path = None
        mag2_meta = None

    ses_val = str(pd_file.entities.get("session") or "")
    run_entity = pd_file.entities.get("run")
    run_val = str(run_entity) if run_entity is not None else None

    return FieldmapRun(
        run_id=_build_run_id(pd_path, subject),
        session=ses_val,
        run=run_val,
        phasediff_path=pd_path,
        phasediff_json_path=pd_json_path,
        magnitude1_path=Path(mag1_file.path),
        magnitude1_json_path=mag1_json_path,
        magnitude2_path=mag2_path,
        magnitude2_json_path=mag2_json_path,
        echo_time1=echo_time1,
        echo_time2=echo_time2,
        delta_te=delta_te,
        metadata=pd_meta,
        mag1_metadata=mag1_meta,
        mag2_metadata=mag2_meta,
    )


def _apply_exclude_filters(
    runs: list[FieldmapRun],
    exclude_patterns: list[str],
) -> tuple[list[FieldmapRun], list[tuple[FieldmapRun, str]]]:
    """Partition candidate runs into kept vs manually excluded runs."""
    matched_patterns: set[str] = set()
    included: list[FieldmapRun] = []
    excluded: list[tuple[FieldmapRun, str]] = []

    for run in runs:
        hit_patterns = [
            pat for pat in exclude_patterns if pat in run.run_id or pat in run.phasediff_path.name
        ]
        if hit_patterns:
            matched_patterns.update(hit_patterns)
            excluded.append((run, "manual_exclude"))
        else:
            included.append(run)

    for pat in exclude_patterns:
        if pat not in matched_patterns:
            logger.warning("--exclude pattern %r matched no candidate runs.", pat)

    return included, excluded


def _validate_delta_te(runs: list[FieldmapRun], subject: str, delta_te_tol: float) -> None:
    dtes = [r.delta_te for r in runs]
    if max(dtes) - min(dtes) <= delta_te_tol:
        return

    grouped = Counter(
        (round(r.echo_time1, 9), round(r.echo_time2, 9), round(r.delta_te, 9))
        for r in runs
    )
    groups_summary = "; ".join(
        f"(EchoTime1={te1:g}, EchoTime2={te2:g}, delta_te={dte:.6f} s): {count} run(s)"
        for (te1, te2, dte), count in sorted(grouped.items())
    )
    raise ValueError(
        f"Mixed Delta TE values across {len(runs)} candidate runs for sub-{subject} "
        f"(tolerance {delta_te_tol:g} s): {groups_summary}. "
        "Use --sessions or --exclude to select a consistent subset."
    )


def _collect_intended_for(
    layout: BIDSLayout,
    subject: str,
    subject_dir: Path,
    norm_session_label: str,
) -> list[str]:
    """Return sorted subject-relative POSIX paths for all magnitude BOLD runs."""
    bold_files = layout.get(
        subject=subject,
        datatype="func",
        suffix="bold",
        extension=[".nii", ".nii.gz"],
    )
    return sorted(
        Path(f.path).relative_to(subject_dir).as_posix()
        for f in bold_files
        if str(f.entities.get("session") or "") != norm_session_label
        and f.entities.get("part") != "phase"
    )


def discover_subject_data(
    bids_dir: Path,
    participant_label: str,
    session_label: str = "meanfmap",
    sessions: list[str] | None = None,
    exclude: list[str] | None = None,
    delta_te_tol: float = 1e-5,
    min_runs: int = 2,
) -> DiscoveryResult:
    """Discover phasediff fieldmaps and target magnitude BOLD runs for one BIDS subject."""
    bids_dir = Path(bids_dir)
    if not bids_dir.is_dir():
        raise FileNotFoundError(f"BIDS directory does not exist: {bids_dir}")

    subject = normalize_entity_label(participant_label, "sub")
    norm_session_label = normalize_entity_label(session_label, "ses")
    norm_sessions = (
        {normalize_entity_label(s, "ses") for s in sessions}
        if sessions is not None
        else None
    )
    exclude_patterns = list(exclude or [])
    if any(not pat.strip() for pat in exclude_patterns):
        raise ValueError("Invalid empty --exclude pattern; provide non-empty substrings.")

    subject_dir = bids_dir / f"sub-{subject}"
    if not subject_dir.is_dir():
        raise ValueError(f"Subject directory not found in BIDS root: {subject_dir}")

    layout = _create_subject_layout(bids_dir, subject)
    all_fmap_files = layout.get(
        subject=subject,
        datatype="fmap",
        extension=[".nii", ".nii.gz"],
    )
    input_fmap_files = [
        f for f in all_fmap_files if str(f.entities.get("session") or "") != norm_session_label
    ]

    phasediff_files = sorted(
        (f for f in input_fmap_files if f.entities.get("suffix") == "phasediff"),
        key=lambda f: str(f.path),
    )
    mag1_files = [f for f in input_fmap_files if f.entities.get("suffix") == "magnitude1"]
    mag2_files = [f for f in input_fmap_files if f.entities.get("suffix") == "magnitude2"]

    skipped_non_phasediff = sorted(
        (
            Path(f.path)
            for f in input_fmap_files
            if f.entities.get("suffix") not in _FMAP_COMPANION_SUFFIXES
        ),
        key=str,
    )
    for skipped_path in skipped_non_phasediff:
        logger.warning(
            "Skipping non-phasediff fieldmap file (unsupported in v1): %s",
            skipped_path,
        )

    candidate_runs: list[FieldmapRun] = []
    for pd_file in phasediff_files:
        parsed = _parse_phasediff_run(pd_file, subject, mag1_files, mag2_files)
        if parsed is not None:
            candidate_runs.append(parsed)

    if norm_sessions is not None:
        candidate_runs = [r for r in candidate_runs if r.session in norm_sessions]

    included_runs, excluded_runs = _apply_exclude_filters(candidate_runs, exclude_patterns)
    if not included_runs:
        raise ValueError(
            f"No candidate phasediff runs found for sub-{subject} (need at least {min_runs})."
        )

    _validate_delta_te(included_runs, subject=subject, delta_te_tol=delta_te_tol)
    if len(included_runs) < min_runs:
        raise ValueError(
            f"Need at least {min_runs} candidate phasediff runs for sub-{subject}, "
            f"found {len(included_runs)}."
        )

    te_pair_counts = Counter((r.echo_time1, r.echo_time2) for r in included_runs)
    echo_time1, echo_time2 = te_pair_counts.most_common(1)[0][0]
    intended_for = _collect_intended_for(layout, subject, subject_dir, norm_session_label)

    return DiscoveryResult(
        subject=subject,
        runs=included_runs,
        excluded_runs=excluded_runs,
        intended_for=intended_for,
        echo_time1=echo_time1,
        echo_time2=echo_time2,
        delta_te=echo_time2 - echo_time1,
        skipped_non_phasediff=skipped_non_phasediff,
    )

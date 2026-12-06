"""Typed data models for meanfieldmap."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Literal


def normalize_entity_label(label: str, prefix: str) -> str:
    """Normalize a BIDS entity label by stripping an optional ``<prefix>-`` prefix."""
    cleaned = label.strip()
    expected_prefix = f"{prefix}-"
    if cleaned.startswith(expected_prefix):
        cleaned = cleaned[len(expected_prefix) :]
    if not cleaned:
        raise ValueError(f"Invalid empty {prefix} label: {label!r}")
    return cleaned


@dataclass(frozen=True)
class FieldmapRun:
    """Single discovered BIDS phasediff fieldmap run and its sibling magnitude images."""

    run_id: str
    session: str
    run: str | None
    phasediff_path: Path
    phasediff_json_path: Path
    magnitude1_path: Path
    magnitude1_json_path: Path
    magnitude2_path: Path | None
    magnitude2_json_path: Path | None
    echo_time1: float
    echo_time2: float
    delta_te: float
    metadata: dict[str, Any]
    mag1_metadata: dict[str, Any]
    mag2_metadata: dict[str, Any] | None


@dataclass
class DiscoveryResult:
    """Result of single-subject multi-session BIDS discovery and validation."""

    subject: str
    runs: list[FieldmapRun]
    excluded_runs: list[tuple[FieldmapRun, str]]
    intended_for: list[str]
    echo_time1: float
    echo_time2: float
    delta_te: float
    skipped_non_phasediff: list[Path] = field(default_factory=list)


@dataclass(frozen=True)
class RunMetrics:
    """Per-run registration, similarity, and outlier QC metrics."""

    run_id: str
    session: str
    run: str | None
    filename: str
    delta_te_s: float
    mag_corr: float
    mag_z: float
    phase_rmse_rad: float
    phase_z: float
    global_phase_offset_rad: float
    fov_overlap: float
    status: Literal["included", "outlier", "excluded"]
    reason: str


@dataclass
class PipelineConfig:
    """Configuration for the meanfieldmap pipeline (mirrors CLI Spec §6)."""

    bids_dir: Path
    participant_label: str
    output_dir: Path | None = None
    qc_dir: Path | None = None
    session_label: str = "meanfmap"
    voxel_size: float | None = 1.0
    reference: Path | None = None
    sessions: list[str] | None = None
    exclude: list[str] | None = None
    phase_z_thresh: float = 3.5
    mag_z_thresh: float = 3.5
    min_mag_corr: float = 0.70
    min_fov_overlap: float = 0.80
    min_coverage_fraction: float = 0.0
    no_outlier_filter: bool = False
    threads: int | None = None
    overwrite: bool = False
    dry_run: bool = False
    min_inliers: int = 2

    def __post_init__(self) -> None:
        self.bids_dir = Path(self.bids_dir)
        self.participant_label = normalize_entity_label(self.participant_label, "sub")
        self.session_label = normalize_entity_label(self.session_label, "ses")

        if self.output_dir is None:
            self.output_dir = self.bids_dir
        else:
            self.output_dir = Path(self.output_dir)

        if self.qc_dir is not None:
            self.qc_dir = Path(self.qc_dir)

        if self.reference is not None:
            self.reference = Path(self.reference)
        elif self.voxel_size is None:
            self.voxel_size = 1.0

        if self.voxel_size is not None and (
            not math.isfinite(self.voxel_size) or self.voxel_size <= 0.0
        ):
            raise ValueError(f"voxel_size must be finite and positive, got {self.voxel_size}")

        if not math.isfinite(self.phase_z_thresh) or self.phase_z_thresh <= 0.0:
            raise ValueError(
                f"phase_z_thresh must be finite and positive, got {self.phase_z_thresh}"
            )

        if not math.isfinite(self.mag_z_thresh) or self.mag_z_thresh <= 0.0:
            raise ValueError(
                f"mag_z_thresh must be finite and positive, got {self.mag_z_thresh}"
            )

        if not math.isfinite(self.min_mag_corr) or not -1.0 <= self.min_mag_corr <= 1.0:
            raise ValueError(
                f"min_mag_corr must be finite and in [-1.0, 1.0], got {self.min_mag_corr}"
            )

        if not math.isfinite(self.min_fov_overlap) or not 0.0 <= self.min_fov_overlap <= 1.0:
            raise ValueError(
                f"min_fov_overlap must be finite and in [0.0, 1.0], got {self.min_fov_overlap}"
            )

        if (
            not math.isfinite(self.min_coverage_fraction)
            or not 0.0 <= self.min_coverage_fraction <= 1.0
        ):
            raise ValueError(
                "min_coverage_fraction must be finite and in [0.0, 1.0], "
                f"got {self.min_coverage_fraction}"
            )

        if self.min_inliers < 1:
            raise ValueError(f"min_inliers must be >= 1, got {self.min_inliers}")

        if self.threads is not None and self.threads < 1:
            raise ValueError(f"threads must be >= 1, got {self.threads}")

        if self.sessions is not None:
            self.sessions = [normalize_entity_label(s, "ses") for s in self.sessions]

        if self.exclude is not None:
            self.exclude = list(self.exclude)


@dataclass
class PipelineResult:
    """Outputs and verification summary produced by a pipeline run."""

    config: PipelineConfig
    discovery: DiscoveryResult
    metrics: list[RunMetrics]
    output_files: dict[str, Path]
    qc_files: dict[str, Path]
    sdcflows_verified: bool | None

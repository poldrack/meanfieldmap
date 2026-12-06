"""Command-line entry point for meanfieldmap."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Sequence

from nibabel.filebasedimages import ImageFileError

from meanfieldmap import __version__
from meanfieldmap.models import PipelineConfig

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser matching Design Spec §6."""
    parser = argparse.ArgumentParser(
        prog="meanfieldmap",
        description=(
            "Rigidly align multi-session BIDS GRE phasediff fieldmaps into an unbiased "
            "oversampled space, filter outliers, average in the complex phase domain, and "
            "write an fMRIPrep-ready BIDS session plus QC report."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "bids_dir",
        type=Path,
        help="Root of input BIDS dataset.",
    )
    parser.add_argument(
        "-p",
        "--participant-label",
        required=True,
        help="Subject label (with or without 'sub-' prefix).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help="BIDS root where sub-<id>/ses-<session_label>/fmap/ is written (defaults to bids_dir).",
    )
    parser.add_argument(
        "--qc-dir",
        type=Path,
        default=None,
        help=(
            "Directory for bids_filter.json, QC TSV, and QC figures "
            "(defaults to <output-dir>/derivatives/meanfieldmap/sub-<id>)."
        ),
    )
    parser.add_argument(
        "--session-label",
        default="meanfmap",
        help="Output BIDS session label (with or without 'ses-' prefix).",
    )

    grid_group = parser.add_mutually_exclusive_group()
    grid_group.add_argument(
        "--voxel-size",
        type=float,
        default=1.0,
        help="Target isotropic voxel size in mm (mutually exclusive with --reference).",
    )
    grid_group.add_argument(
        "--reference",
        type=Path,
        default=None,
        help="Reference NIfTI image defining the exact target grid and affine.",
    )

    parser.add_argument(
        "--sessions",
        nargs="+",
        action="extend",
        default=None,
        help="Optional subset of input session labels to include.",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=None,
        help="Repeatable run identifier or filename substring to manually exclude.",
    )
    parser.add_argument(
        "--phase-z-thresh",
        type=float,
        default=3.5,
        help="Modified z-score threshold for high circular phase residual.",
    )
    parser.add_argument(
        "--mag-z-thresh",
        type=float,
        default=3.5,
        help="Modified z-score threshold for low magnitude correlation.",
    )
    parser.add_argument(
        "--min-mag-corr",
        type=float,
        default=0.70,
        help="Absolute minimum magnitude correlation floor.",
    )
    parser.add_argument(
        "--min-fov-overlap",
        type=float,
        default=0.80,
        help="Minimum consensus brain mask FOV overlap fraction.",
    )
    parser.add_argument(
        "--min-coverage-fraction",
        type=float,
        default=0.0,
        help="Minimum fraction of inliers required per output voxel (0.0 = union FOV W >= 0.5).",
    )
    parser.add_argument(
        "--no-outlier-filter",
        action="store_true",
        default=False,
        help="Compute QC metrics without rejecting any runs.",
    )
    parser.add_argument(
        "--min-inliers",
        type=int,
        default=2,
        help="Minimum number of surviving inlier runs required.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Number of ITK/ANTs threads (sets ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Overwrite existing ses-<session_label> output directory.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Run full registration and outlier QC without writing BIDS session outputs.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def _parse_sessions_arg(raw_sessions: list[str] | None) -> list[str] | None:
    if raw_sessions is None:
        return None
    parsed: list[str] = []
    for item in raw_sessions:
        if "," in item:
            parsed.extend(part.strip() for part in item.split(","))
        else:
            parsed.append(item)
    return parsed


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for meanfieldmap."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.threads is not None and args.threads >= 1:
        os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(args.threads)

    voxel_size = None if args.reference is not None else args.voxel_size

    try:
        config = PipelineConfig(
            bids_dir=args.bids_dir,
            participant_label=args.participant_label,
            output_dir=args.output_dir,
            qc_dir=args.qc_dir,
            session_label=args.session_label,
            voxel_size=voxel_size,
            reference=args.reference,
            sessions=_parse_sessions_arg(args.sessions),
            exclude=args.exclude,
            phase_z_thresh=args.phase_z_thresh,
            mag_z_thresh=args.mag_z_thresh,
            min_mag_corr=args.min_mag_corr,
            min_fov_overlap=args.min_fov_overlap,
            min_coverage_fraction=args.min_coverage_fraction,
            no_outlier_filter=args.no_outlier_filter,
            threads=args.threads,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
            min_inliers=args.min_inliers,
        )
        from meanfieldmap.pipeline import run_pipeline

        run_pipeline(config)
    except (ValueError, OSError, RuntimeError, ImageFileError) as exc:
        logger.error("%s", exc)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

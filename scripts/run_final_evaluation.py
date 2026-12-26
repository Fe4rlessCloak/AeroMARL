#!/usr/bin/env python3
"""Run the final held-out test comparison and write report-ready artifacts.

Evaluates the Part 1 baseline explorer and every selected learned checkpoint
for all evaluation presets and training seeds on the untouched test split
(seeds 10000–10099, 100 scenarios per preset per method by default). Baseline
and learned methods use identical scenario seeds, learned actions are greedy
deterministic argmax actions, and all five Part 1 metrics keep their unchanged
formulas. Outputs are written under ``<results-dir>/final_evaluation/`` as
reproducible JSON/CSV/PNG artifacts and a Markdown report table.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aeromarl import (  # noqa: E402
    DEFAULT_FINAL_EVALUATION_TRAINING_SEEDS,
    DEFAULT_TEST_SCENARIO_COUNT,
    PRESET_NAMES,
    run_final_evaluation,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the baseline explorer and selected learned checkpoints "
            "on the untouched test scenarios and write per-preset plus "
            "aggregate JSON/CSV/Markdown/PNG comparison artifacts."
        )
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "results",
        help=(
            "base results directory containing "
            "train_<preset>_seed_<seed>/checkpoint.pt for each selected run; "
            "final evaluation artifacts default to <results-dir>/final_evaluation"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "artifact output directory (default: "
            "<results-dir>/final_evaluation)"
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="explicit evaluation device, for example cpu or cuda (default: cpu)",
    )
    parser.add_argument(
        "--scenario-count",
        type=int,
        default=DEFAULT_TEST_SCENARIO_COUNT,
        help=(
            "number of held-out test scenarios per preset per method "
            f"(default: {DEFAULT_TEST_SCENARIO_COUNT}; maximum 100)"
        ),
    )
    parser.add_argument(
        "--presets",
        nargs="+",
        choices=PRESET_NAMES,
        default=list(PRESET_NAMES),
        help=(
            "evaluation presets to compare (default: all presets: "
            f"{', '.join(PRESET_NAMES)})"
        ),
    )
    parser.add_argument(
        "--training-seeds",
        nargs="+",
        type=int,
        default=list(DEFAULT_FINAL_EVALUATION_TRAINING_SEEDS),
        help=(
            "training seeds whose selected checkpoints are compared "
            "(default: 0 1 2)"
        ),
    )
    parser.add_argument(
        "--legal-move-masking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="require masked checkpoints (default: require unmasked checkpoints)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = run_final_evaluation(
            results_dir=args.results_dir,
            output_dir=args.output_dir,
            presets=args.presets,
            training_seeds=args.training_seeds,
            scenario_count=args.scenario_count,
            device=args.device,
            expected_legal_move_masking=args.legal_move_masking,
        )
    except (ValueError, TypeError, OSError) as error:
        parser.error(str(error))

    print(
        f"AeroMARL final held-out test evaluation: split {result.split}, "
        f"scenarios {len(result.seeds)} "
        f"({result.seeds[0]}–{result.seeds[-1]}), presets "
        f"{', '.join(result.presets)}, training seeds "
        f"{', '.join(str(seed) for seed in result.training_seeds)}, "
        f"device {args.device}"
    )
    for preset in result.presets:
        entry = result.summary_payload["preset_results"][preset]
        baseline = entry["baseline"]
        aggregate = entry["learned_seed_aggregate"]["per_metric"]
        print(
            f"{preset}: baseline detection "
            f"{baseline['metrics']['survivor_detection_rate']['mean']:.3f}, "
            f"coverage "
            f"{baseline['metrics']['exploration_coverage']['mean']:.3f}; "
            f"learned seed mean detection "
            f"{aggregate['survivor_detection_rate']['mean']:.3f}, "
            f"coverage "
            f"{aggregate['exploration_coverage']['mean']:.3f}; "
            f"baseline excluded "
            f"{baseline['excluded_episode_count']}, learned total excluded "
            f"{entry['learned_pooled']['excluded_episode_count']}"
        )
        comparison = result.comparisons[preset]
        print(f"  per-preset JSON: {comparison.json_path}")
        print(f"  per-preset summary CSV: {comparison.summary_csv_path}")
        print(f"  per-preset episodes CSV: {comparison.episodes_csv_path}")
    print(f"Summary JSON: {result.summary_json_path}")
    print(f"Comparison CSV: {result.comparison_csv_path}")
    print(f"Comparison Markdown: {result.comparison_markdown_path}")
    print(f"Per-training-seed CSV: {result.per_training_seed_csv_path}")
    print(f"Seed variability CSV: {result.seed_variability_csv_path}")
    for key in sorted(result.plot_paths):
        print(f"Plot ({key}): {result.plot_paths[key]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

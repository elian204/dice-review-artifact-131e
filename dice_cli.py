from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, MutableMapping, Sequence

from conformance_experiments import compare_window_based_baselines

DEFAULT_VARIATIONS: List[Dict[str, Any]] = [
    {
        "use_memo": False,
        "nonsync_density_tolerance": 0.1,
    }
]


def _add_boolean_flag(
    parser: argparse.ArgumentParser,
    name: str,
    default: bool,
    help_text: str,
) -> None:
    flag = name.replace("_", "-")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(f"--{flag}", dest=name, action="store_true", help=f"Enable {help_text}.")
    group.add_argument(f"--no-{flag}", dest=name, action="store_false", help=f"Disable {help_text}.")
    parser.set_defaults(**{name: default})


def _load_variations(path: Path | None) -> List[Dict[str, Any]]:
    if path is None:
        return DEFAULT_VARIATIONS

    data = json.loads(path.read_text())
    if not isinstance(data, list) or not all(isinstance(item, MutableMapping) for item in data):
        raise ValueError("Variations file must contain a JSON list of objects.")
    return [dict(item) for item in data]


def _to_builtin_containers(value: Any) -> Any:
    """Convert nested containers with custom factories into pickle-friendly types."""
    if isinstance(value, dict):
        return {key: _to_builtin_containers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_builtin_containers(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_builtin_containers(item) for item in value)
    return value


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run DICE conformance experiments without relying on the notebook."
    )

    parser.add_argument("--df-name", default="sample_log.csv", help="Dataset file name.")
    parser.add_argument("--data-path", type=Path, default=Path("sample_data"), help="Base data directory.")
    parser.add_argument("--subfolder", default=None, help="Optional subfolder inside the data path.")
    parser.add_argument("--n-train-traces", type=int, default=4, help="Number of training traces.")
    parser.add_argument("--n-test-traces", type=int, default=2, help="Number of testing traces.")
    parser.add_argument(
        "--window-lengths",
        type=int,
        nargs="+",
        default=[4],
        help="Window lengths passed to compare_window_based_baselines.",
    )
    parser.add_argument("--min-len", type=int, default=0, help="Minimum trace length filter.")
    parser.add_argument("--max-len", type=int, default=None, help="Maximum trace length filter.")
    parser.add_argument("--portion", type=float, default=0.2, help="Portion parameter for WCB checking.")
    parser.add_argument("--random-seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument(
        "--max-successive-merges",
        type=int,
        default=2,
        help="Maximum number of successive merges for the conformance algorithm.",
    )
    parser.add_argument(
        "--nonsync-density",
        type=float,
        default=0.1,
        help="Default non-synchronous density tolerance (can be overridden per variation).",
    )
    parser.add_argument(
        "--variations-file",
        type=Path,
        help="Optional JSON file describing parameter overrides for each variation.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Directory where per-variation summaries and diagnostics should be written.",
    )
    parser.add_argument(
        "--train-cases",
        nargs="+",
        help="Explicit case identifiers to use for training.",
    )
    parser.add_argument(
        "--test-cases",
        nargs="+",
        help="Explicit case identifiers to use for testing.",
    )
    parser.add_argument("--model-path", help="Optional model path when read_model_from_file is enabled.")
    parser.add_argument("--map-dict-path", type=Path, help="JSON file containing the activity map dictionary.")

    _add_boolean_flag(parser, "use_heuristics", default=False, help_text="heuristics during conformance checking")
    _add_boolean_flag(
        parser,
        "read_model_from_file",
        default=False,
        help_text="reading an existing model instead of deriving it",
    )
    _add_boolean_flag(
        parser,
        "print_dataset_stats",
        default=True,
        help_text="printing dataset statistics returned by the helper utilities",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_argument_parser()
    args = parser.parse_args(argv)

    variations = _load_variations(args.variations_file)
    data_path = args.data_path.resolve()
    csv_full_path = data_path / args.subfolder / args.df_name if args.subfolder else data_path / args.df_name

    if args.map_dict_path:
        map_dict = json.loads(args.map_dict_path.read_text())
    else:
        map_dict = None

    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"CSV file: {csv_full_path}")
    print(f"Number of variations: {len(variations)}")

    common_params = {
        "df_name": args.df_name,
        "n_train_traces": args.n_train_traces,
        "n_test_traces": args.n_test_traces,
        "window_overlap": 0,
        "window_lengths_lst": args.window_lengths,
        "n_final_markings_lst": [1],
        "min_len": args.min_len,
        "max_len": args.max_len,
        "use_heuristics": args.use_heuristics,
        "read_model_from_file": args.read_model_from_file,
        "return_model": True,
        "data_path": str(data_path),
        "subfolder": args.subfolder,
        "print_dataset_stats": args.print_dataset_stats,
        "return_test_df": True,
        "portion": args.portion,
        "test_cases": args.test_cases,
        "train_cases": args.train_cases,
        "max_successive_merges": args.max_successive_merges,
        "random_seed": args.random_seed,
        "nonsync_density_tolerance": args.nonsync_density,
        "map_dict": map_dict,
        "model_path": args.model_path,
    }

    results: List[Dict[str, Path]] = []

    for idx, variation in enumerate(variations, start=1):
        print(f"\nRunning variation {idx}: {variation}")
        params = {**common_params, **variation}
        summary_df, model, alignments, test_df = compare_window_based_baselines(**params)
        print(f"Variation {idx} completed with {len(summary_df)} summary rows.")

        if args.output_dir:
            variation_prefix = args.output_dir / f"variation_{idx}"
            summary_path = variation_prefix.with_suffix(".csv")
            alignment_path = variation_prefix.with_suffix(".alignments.pkl")
            test_path = variation_prefix.with_suffix(".test.csv")

            summary_df.to_csv(summary_path, index=False)
            with alignment_path.open("wb") as fh:
                pickle.dump(_to_builtin_containers(alignments), fh)
            test_df.to_csv(test_path, index=False)

            results.append(
                {
                    "summary": summary_path,
                    "alignments": alignment_path,
                    "test_df": test_path,
                }
            )

    if args.output_dir and results:
        print("\nArtifacts saved:")
        for idx, artifact in enumerate(results, start=1):
            print(f"  Variation {idx}:")
            print(f"    summary: {artifact['summary']}")
            print(f"    alignments: {artifact['alignments']}")
            print(f"    test df: {artifact['test_df']}")

    print("\nAll variations finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

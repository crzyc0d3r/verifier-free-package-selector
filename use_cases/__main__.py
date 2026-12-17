"""CLI entrypoint enabling `python -B -m use_cases --json`."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from . import run_all_use_cases


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="use_cases",
        description="Run all practical real-world use cases for verifier-free-package-selector.",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output")
    parser.add_argument("--seed", type=int, default=20261216, help="Deterministic PRNG seed")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        payload = run_all_use_cases(seed=args.seed)
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))
        return 2

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        for entry in payload["use_cases"]:
            print(f"=== [{entry['slug']}] {entry['title']} ===")
            print(entry["summary"])
            for k, v in sorted(entry["metrics"].items()):
                print(f"  {k}: {v}")
            print()
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""00: Synthetic metric tests before any CPG simulation."""
from __future__ import annotations

import argparse
from pathlib import Path

from experiment.article1_direct.common import resolve_run_dir, write_json
from experiment.article1_direct.tests import run_tests


def main(run_dir: Path | None = None) -> dict:
    run_dir = run_dir or resolve_run_dir()
    payload = run_tests()
    write_json(run_dir / "qa" / "synthetic_metric_tests.json", payload)
    if not payload["passed"]:
        raise RuntimeError(f"synthetic tests failed: {payload}")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    args = parser.parse_args()
    print(main(Path(args.run_dir) if args.run_dir else None))

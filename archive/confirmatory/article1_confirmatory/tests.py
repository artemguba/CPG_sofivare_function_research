"""Acceptance tests required by the article-1 TZ."""
from __future__ import annotations

import pandas as pd

from experiment.article1_confirmatory.v6_narrow import _grid_from_centers


def test_no_hot_zone() -> None:
    empty = pd.DataFrame(columns=["i_flex", "i_ext", "M_mean"])
    points, parents = _grid_from_centers(empty, [-1.0, 0.0, 1.0], "L0")
    assert points == []
    assert parents == {}


def test_refinement_parentage() -> None:
    centers = pd.DataFrame({"i_flex": [10.0, 12.0], "i_ext": [10.0, 10.0], "M_mean": [0.8, 0.9]})
    points, parents = _grid_from_centers(centers, [-1.0, 0.0, 1.0], "L0")
    assert points
    for key in points:
        parent_id, parent_level = parents[key]
        assert parent_level == "L0"
        assert parent_id.startswith("L0:")
        assert parent_id.count(":") == 2


def run_all() -> dict[str, str]:
    results = {}
    for name, fn in (
        ("test_no_hot_zone", test_no_hot_zone),
        ("test_refinement_parentage", test_refinement_parentage),
    ):
        try:
            fn()
            results[name] = "PASS"
        except Exception as exc:
            results[name] = f"FAIL: {exc}"
    return results


if __name__ == "__main__":
    out = run_all()
    failed = [k for k, v in out.items() if v != "PASS"]
    for k, v in out.items():
        print(f"{k}: {v}")
    raise SystemExit(1 if failed else 0)

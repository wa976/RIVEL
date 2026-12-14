"""Check results/ against Supp. Table 13."""
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

METRICS = (
    "oracle_loc_f1_seen",
    "oracle_loc_f1_unseen",
    "recall5_seen",
    "recall5_unseen",
)
NESTED_METRICS = (
    ("oracle_map", "seen"),
    ("oracle_map", "unseen"),
    ("e2e_map", "seen"),
    ("e2e_map", "unseen"),
)

SUPPLEMENT_VALUES = {
    "75-25": (76.3, 65.6, 32.3, 26.5, 82.0, 65.7, 28.8, 21.9),
    "50-50": (75.0, 66.1, 31.9, 25.4, 73.0, 63.5, 27.9, 21.2),
}


def mean_std(values):
    array = np.asarray(values, dtype=float)
    return round(float(array.mean()), 4), round(float(array.std()), 4)


def recompute(runs):
    aggregate = {}
    flat_metrics = (
        "oracle_loc_f1_seen",
        "oracle_loc_f1_unseen",
        "recall5_seen",
        "recall5_unseen",
        "recall1_seen",
        "recall1_unseen",
    )
    for metric in flat_metrics:
        aggregate[metric] = mean_std([run[metric] for run in runs])
    for metric in ("e2e_map", "oracle_map"):
        for group in ("seen", "unseen", "all"):
            aggregate[f"{metric}_{group}"] = mean_std(
                [run[metric][group] for run in runs]
            )
    return aggregate


def reported_row(aggregate):
    values = (
        aggregate["oracle_loc_f1_seen"][0] * 100,
        aggregate["oracle_loc_f1_unseen"][0] * 100,
        aggregate["oracle_map_seen"][0],
        aggregate["oracle_map_unseen"][0],
        aggregate["recall5_seen"][0] * 100,
        aggregate["recall5_unseen"][0] * 100,
        aggregate["e2e_map_seen"][0],
        aggregate["e2e_map_unseen"][0],
    )
    return tuple(round(value, 1) for value in values)


def validate(tag):
    runs = json.loads((RESULTS / f"results_{tag}.json").read_text())
    stored = json.loads((RESULTS / f"results_{tag}_agg.json").read_text())

    assert len(runs) == 10, f"{tag}: expected 10 runs"
    assert sorted(run["seed"] for run in runs) == list(range(10))

    computed = recompute(runs)
    stored_aggregate = {
        key: tuple(value) for key, value in stored["agg"].items()
    }
    assert computed == stored_aggregate, f"{tag}: raw and aggregate JSON differ"

    row = reported_row(computed)
    assert row == SUPPLEMENT_VALUES[tag], (
        f"{tag}: stored results {row} do not match supplement "
        f"{SUPPLEMENT_VALUES[tag]}"
    )
    print(f"{tag}: 10 seeds, aggregate JSON, and supplement table all match")


if __name__ == "__main__":
    validate("75-25")
    validate("50-50")

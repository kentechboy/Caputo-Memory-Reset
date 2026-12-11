#!/usr/bin/env python3
"""Compare complete-clearing Chen designs at the same operating states.

Reads archived experiment 44 points without modifying them. Each input condition
may select its cheapest eligible scalar channel and previously optimized design.
The result describes excitation followed by redesign, not fixed-design monotonicity
or an empirical minimum number of repetitions. Only the Python standard library
is required. With no --output argument, print the JSON summary to standard output.
"""

from pathlib import Path
import argparse
import csv
import hashlib
import json
import statistics

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/revision/exp44_complete_clearing_points.csv"


def analyze():
    with SOURCE.open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["model"] == "chen"]
    if not rows:
        raise ValueError("No Chen operating points in the archived source")
    indexed = {}
    for row in rows:
        order, point, input_level, channel = (
            float(row["alpha"]),
            int(row["point"]),
            float(row["u0"]),
            int(row["channel"]),
        )
        key = (order, point, input_level, channel)
        if key in indexed:
            raise ValueError(f"Duplicate operating-point/channel row: {key}")
        if input_level not in (0.0, 1.0) or row["feasible"] not in ("True", "False"):
            raise ValueError(f"Unexpected input or eligibility value: {key}")
        if float(row["theta"]) != 0.0 or float(row["M_pre"]) != 0.0:
            raise ValueError(f"Source is not a complete-clearing design: {key}")
        indexed[key] = row

    comparisons = []
    for order in sorted({key[0] for key in indexed}):
        points = sorted({key[1] for key in indexed if key[0] == order})
        best, channel_ratios = {}, []
        for point in points:
            states = set()
            for input_level in (0.0, 1.0):
                eligible = []
                for channel in range(3):
                    key = (order, point, input_level, channel)
                    row = indexed[key]
                    states.add(tuple(float(row[name]) for name in ("x1", "x2", "x3")))
                    if row["feasible"] == "True":
                        count = int(row["R_suff"])
                        if count < 1:
                            raise ValueError(f"Nonpositive sufficient count: {key}")
                        eligible.append((count, channel, row))
                if eligible:
                    # The source experiment resolves equal counts by channel order.
                    best[point, input_level] = min(eligible, key=lambda item: item[:2])
            if len(states) != 1:
                raise ValueError(
                    f"Input conditions use different states: {(order, point)}"
                )
            for channel in range(3):
                no_input = indexed[order, point, 0.0, channel]
                with_input = indexed[order, point, 1.0, channel]
                if no_input["feasible"] == with_input["feasible"] == "True":
                    channel_ratios.append(
                        int(no_input["R_suff"]) / int(with_input["R_suff"])
                    )

        common = [
            point for point in points if (point, 0.0) in best and (point, 1.0) in best
        ]
        if not common or not channel_ratios:
            raise ValueError(f"No paired eligible designs for order {order}")
        paired = []
        for point in common:
            before_count, before_channel, before = best[point, 0.0]
            after_count, after_channel, after = best[point, 1.0]
            paired.append(
                {
                    "point": point,
                    "R_no_input": before_count,
                    "R_with_input": after_count,
                    "count_ratio": before_count / after_count,
                    "channel_no_input": before_channel,
                    "channel_with_input": after_channel,
                    "lag_no_input": float(before["lag"]),
                    "lag_with_input": float(after["lag"]),
                    "radius_no_input": float(before["radius"]),
                    "radius_with_input": float(after["radius"]),
                    "sensor_time_no_input": float(before["sensor_time"]),
                    "sensor_time_with_input": float(after["sensor_time"]),
                }
            )
        ratios = [pair["count_ratio"] for pair in paired]
        comparisons.append(
            {
                "alpha": order,
                "common_points": len(common),
                "median_paired_count_ratio": statistics.median(ratios),
                "min_paired_count_ratio": min(ratios),
                "max_paired_count_ratio": max(ratios),
                "same_channel_pairs": len(channel_ratios),
                "same_channel_median_ratio": statistics.median(channel_ratios),
                "input_recovers_points": sum(
                    (point, 1.0) in best and (point, 0.0) not in best
                    for point in points
                ),
                "same_selected_channel": sum(
                    pair["channel_no_input"] == pair["channel_with_input"]
                    for pair in paired
                ),
                "same_selected_lag": sum(
                    pair["lag_no_input"] == pair["lag_with_input"] for pair in paired
                ),
                "same_selected_radius": sum(
                    pair["radius_no_input"] == pair["radius_with_input"]
                    for pair in paired
                ),
                "same_selected_sensor_time": sum(
                    pair["sensor_time_no_input"] == pair["sensor_time_with_input"]
                    for pair in paired
                ),
                "paired_points": paired,
            }
        )
    return {
        "source": str(SOURCE.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "scope": (
            "Within-state comparison of the smallest sufficient counts after separate "
            "optimization over the same declared scalar-channel/design menu; input "
            "amplitude has one percent uncertainty. Not a fixed-design causal estimate "
            "or an observed minimum repetition count."
        ),
        "comparisons": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="New JSON file; default prints to standard output"
    )
    args = parser.parse_args()
    output = args.output.resolve() if args.output else None
    if output is not None:
        protected = ("data", "code", "scripts", "tests", "docs")
        if output == ROOT or any(
            output.is_relative_to(ROOT / name) for name in protected
        ):
            parser.error("Output must not replace source files or archived data")
        if output.exists():
            parser.error(f"Output exists: {output}. Choose a new path")
    result = json.dumps(analyze(), indent=2, allow_nan=False) + "\n"
    if output is None:
        print(result, end="")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x") as handle:
            handle.write(result)
        print(f"Wrote {output}")


if __name__ == "__main__":
    main()

"""
Запуск экспериментов на всех инстансах Set A, B, E.
Сохраняет результаты в results.csv.
"""
from __future__ import annotations
import csv
from pathlib import Path
import sys

from vrp_io import (
    parse_vrp,
    get_optimal_from_sol,
    get_optimal_from_comment,
    discover_instances,
)
from solver import iterated_local_search
from config import ILS_PARAMS


def main() -> None:
    data_dir = Path(__file__).resolve().parent
    instances = discover_instances(data_dir)
    out_path = data_dir / "results.csv"

    rows: list[dict] = []
    for vrp_path, sol_path, set_name in instances:
        name = vrp_path.stem
        print(f"Running {set_name}/{name} ...", flush=True)
        try:
            instance = parse_vrp(vrp_path)
        except Exception as e:
            print(f"  ERROR parse: {e}", flush=True)
            continue

        optimal = None
        if sol_path:
            optimal = get_optimal_from_sol(sol_path)
        if optimal is None:
            optimal = get_optimal_from_comment(vrp_path)
        if optimal is None or optimal <= 0:
            print(f"  SKIP: no optimal value", flush=True)
            continue

        routes, cost, info = iterated_local_search(instance, ILS_PARAMS)
        time_sec = info["time_seconds"]
        deviation_pct = (cost - optimal) / optimal * 100.0 if optimal else 0.0

        rows.append({
            "set": set_name,
            "instance": name,
            "dimension": instance.dimension,
            "optimal": optimal,
            "cost": round(cost, 2),
            "deviation_pct": round(deviation_pct, 2),
            "time_sec": round(time_sec, 2),
            "iterations": info["iterations"],
        })
        print(f"  cost={cost:.0f} optimal={optimal} dev={deviation_pct:.1f}% time={time_sec:.1f}s", flush=True)

    if not rows:
        print("No results to write.")
        return

    fieldnames = ["set", "instance", "dimension", "optimal", "cost", "deviation_pct", "time_sec", "iterations"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    avg_dev = sum(r["deviation_pct"] for r in rows) / len(rows)
    print(f"\nWrote {out_path}. Instances: {len(rows)}. Average deviation: {avg_dev:.2f}%")


if __name__ == "__main__":
    main()
    sys.exit(0)

"""
Анализ результатов экспериментов: зависимость качества и времени
от размерности задачи и типа набора (A, B, E).
"""
from __future__ import annotations
import csv
from pathlib import Path
from collections import defaultdict

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False


def load_results(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["dimension"] = int(r["dimension"])
            r["deviation_pct"] = float(r["deviation_pct"])
            r["time_sec"] = float(r["time_sec"])
            rows.append(r)
    return rows


def run_analysis(results_path: str | Path, output_dir: str | Path | None = None) -> None:
    results_path = Path(results_path)
    output_dir = output_dir or results_path.parent
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_results(results_path)
    if not data:
        print("No data in", results_path)
        return

    # Исключаем выбросы с отрицательным отклонением (ошибки парсинга)
    data = [r for r in data if r["deviation_pct"] >= 0]
    if not data:
        return

    # Сводка по всем
    avg_dev_all = sum(r["deviation_pct"] for r in data) / len(data)
    avg_time_all = sum(r["time_sec"] for r in data) / len(data)
    print("=== Сводка по всем инстансам ===")
    print(f"Инстансов: {len(data)}, среднее отклонение: {avg_dev_all:.2f}%, среднее время: {avg_time_all:.2f} с")

    # По набору (A, B, E)
    by_set: dict[str, list[dict]] = defaultdict(list)
    for r in data:
        by_set[r["set"]].append(r)
    print("\n=== По типу набора ===")
    for s in ("A", "B", "E"):
        if s not in by_set:
            continue
        subset = by_set[s]
        avg_d = sum(r["deviation_pct"] for r in subset) / len(subset)
        avg_t = sum(r["time_sec"] for r in subset) / len(subset)
        print(f"  Set {s}: инстансов {len(subset)}, ср. отклонение {avg_d:.2f}%, ср. время {avg_t:.2f} с")

    # По размерности (группы)
    by_dim: dict[str, list[dict]] = defaultdict(list)
    for r in data:
        n = r["dimension"]
        if n <= 40:
            key = "n<=40"
        elif n <= 60:
            key = "41-60"
        elif n <= 80:
            key = "61-80"
        else:
            key = "n>80"
        by_dim[key].append(r)
    print("\n=== By dimension ===")
    for key in ["n<=40", "41-60", "61-80", "n>80"]:
        if key not in by_dim:
            continue
        subset = by_dim[key]
        avg_d = sum(r["deviation_pct"] for r in subset) / len(subset)
        avg_t = sum(r["time_sec"] for r in subset) / len(subset)
        print(f"  {key}: инстансов {len(subset)}, ср. отклонение {avg_d:.2f}%, ср. время {avg_t:.2f} с")

    if HAS_PLOT:
        fig, axes = plt.subplots(2, 1, figsize=(8, 8))

        # График 1: отклонение от оптимума в зависимости от размерности (по наборам)
        ax1 = axes[0]
        for s, marker, label in [("A", "o", "Set A"), ("B", "s", "Set B"), ("E", "^", "Set E")]:
            if s not in by_set:
                continue
            subset = by_set[s]
            dims = [r["dimension"] for r in subset]
            devs = [r["deviation_pct"] for r in subset]
            ax1.scatter(dims, devs, marker=marker, label=label, alpha=0.8)
        ax1.set_xlabel("Размерность n")
        ax1.set_ylabel("Отклонение от оптимума, %")
        ax1.set_title("Качество решения в зависимости от размерности и типа набора")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # График 2: время решения в зависимости от размерности
        ax2 = axes[1]
        for s, marker, label in [("A", "o", "Set A"), ("B", "s", "Set B"), ("E", "^", "Set E")]:
            if s not in by_set:
                continue
            subset = by_set[s]
            dims = [r["dimension"] for r in subset]
            times = [r["time_sec"] for r in subset]
            ax2.scatter(dims, times, marker=marker, label=label, alpha=0.8)
        ax2.set_xlabel("Размерность n")
        ax2.set_ylabel("Время, с")
        ax2.set_title("Время решения в зависимости от размерности и типа набора")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = output_dir / "analysis_plots.png"
        plt.savefig(plot_path, dpi=120)
        plt.close()
        print(f"\nГрафики сохранены: {plot_path}")

    # Таблица для презентации (среднее отклонение по набору и размерности)
    print("\n=== Таблица: среднее отклонение (%) по набору и размерности ===")
    matrix: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in data:
        n = r["dimension"]
        if n <= 40:
            dim_key = "n<=40"
        elif n <= 60:
            dim_key = "41-60"
        elif n <= 80:
            dim_key = "61-80"
        else:
            dim_key = "n>80"
        matrix[r["set"]][dim_key].append(r["deviation_pct"])
    dim_keys = ["n<=40", "41-60", "61-80", "n>80"]
    print("Set\t" + "\t".join(dim_keys))
    for s in ("A", "B", "E"):
        row = [s]
        for dk in dim_keys:
            vals = matrix[s].get(dk, [])
            row.append(f"{sum(vals)/len(vals):.1f}" if vals else "-")
        print("\t".join(row))


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    run_analysis(base / "results.csv", base)

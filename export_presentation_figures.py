"""
Скрипт сохраняет графики для презентации из results.csv и одного инстанса.
Запуск: python export_presentation_figures.py
Требует: matplotlib. Результат: папка presentation_images/ с PNG.
"""
import csv
from pathlib import Path
import sys
from collections import defaultdict

BASE = Path(__file__).resolve().parent
OUT_DIR = BASE / "presentation_images"
OUT_DIR.mkdir(exist_ok=True)

results_path = BASE / "results.csv"
if not results_path.exists():
    print("Сначала запустите run_experiments.py", file=sys.stderr)
    sys.exit(1)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Загрузка results без pandas
rows = []
with open(results_path, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        r["dimension"] = int(r["dimension"])
        r["deviation_pct"] = float(r["deviation_pct"])
        r["time_sec"] = float(r["time_sec"])
        rows.append(r)

by_set = defaultdict(lambda: {"dev": [], "time": []})
for r in rows:
    by_set[r["set"]]["dev"].append(r["deviation_pct"])
    by_set[r["set"]]["time"].append(r["time_sec"])

# 1) Сводка по наборам
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
sets_order = ["A", "B", "E"]
mean_dev = [np.mean(by_set[s]["dev"]) for s in sets_order if s in by_set]
mean_time = [np.mean(by_set[s]["time"]) for s in sets_order if s in by_set]
labels = [s for s in sets_order if s in by_set]
x = range(len(labels))
axes[0].bar(x, mean_dev, color="steelblue")
axes[0].set_xticks(x)
axes[0].set_xticklabels(labels)
axes[0].set_title("Среднее отклонение от оптимума по набору (%)")
axes[1].bar(x, mean_time, color="coral")
axes[1].set_xticks(x)
axes[1].set_xticklabels(labels)
axes[1].set_title("Среднее время решения по набору (с)")
plt.tight_layout()
plt.savefig(OUT_DIR / "fig_by_set.png", dpi=120, bbox_inches="tight")
plt.close()
print("Saved", OUT_DIR / "fig_by_set.png")

# 2) Зависимость от размерности
fig, axes = plt.subplots(2, 1, figsize=(8, 7))
markers = {"A": "o", "B": "s", "E": "^"}
for s in sets_order:
    sub = [r for r in rows if r["set"] == s]
    if not sub:
        continue
    dims = [r["dimension"] for r in sub]
    devs = [r["deviation_pct"] for r in sub]
    axes[0].scatter(dims, devs, marker=markers.get(s, "o"), label=f"Set {s}", alpha=0.8)
axes[0].set_xlabel("Размерность n")
axes[0].set_ylabel("Отклонение от оптимума (%)")
axes[0].set_title("Качество от размерности и типа набора")
axes[0].legend()
axes[0].axhline(y=10, color="gray", linestyle="--", alpha=0.7)
for s in sets_order:
    sub = [r for r in rows if r["set"] == s]
    if not sub:
        continue
    dims = [r["dimension"] for r in sub]
    times = [r["time_sec"] for r in sub]
    axes[1].scatter(dims, times, marker=markers.get(s, "o"), label=f"Set {s}", alpha=0.8)
axes[1].set_xlabel("Размерность n")
axes[1].set_ylabel("Время (с)")
axes[1].set_title("Время решения от размерности и типа набора")
axes[1].legend()
plt.tight_layout()
plt.savefig(OUT_DIR / "fig_dimension.png", dpi=120, bbox_inches="tight")
plt.close()
print("Saved", OUT_DIR / "fig_dimension.png")

# 3) Маршруты для A-n32-k5
from vrp_io import parse_vrp
from solver import iterated_local_search
from config import ILS_PARAMS

vrp_path = BASE / "A" / "A-n32-k5.vrp"
inst = parse_vrp(vrp_path)
routes, cost, _ = iterated_local_search(inst, ILS_PARAMS)
depot = inst.depot
coords = inst.coords

x_depot, y_depot = coords[depot]
x_cust = [coords[c][0] for c in inst.customers()]
y_cust = [coords[c][1] for c in inst.customers()]

fig, ax = plt.subplots(figsize=(8, 8))
ax.scatter(x_depot, y_depot, c="black", s=120, marker="s", label="Депо", zorder=3)
ax.scatter(x_cust, y_cust, c="gray", s=50, alpha=0.8, label="Клиенты", zorder=2)
colors = plt.cm.tab10(np.linspace(0, 1, max(len(routes), 1)))
for ri, route in enumerate(routes):
    if not route:
        continue
    xs = [x_depot] + [coords[c][0] for c in route] + [x_depot]
    ys = [y_depot] + [coords[c][1] for c in route] + [y_depot]
    ax.plot(xs, ys, c=colors[ri % len(colors)], linewidth=1.5, alpha=0.8)
ax.set_title(f"Маршруты: {inst.name} (cost = {cost:.0f})")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.legend(loc="upper right")
ax.set_aspect("equal")
plt.tight_layout()
plt.savefig(OUT_DIR / "fig_routes.png", dpi=120, bbox_inches="tight")
plt.close()
print("Saved", OUT_DIR / "fig_routes.png")

print("Done. Figures in", OUT_DIR)

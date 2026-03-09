"""
Парсер файлов .vrp и .sol для CVRP (Capacitated Vehicle Routing Problem).
Формат: http://vrp.atd-lab.inf.puc-rio.br/
"""
from __future__ import annotations
import re
from pathlib import Path
from dataclasses import dataclass, field
import math


@dataclass
class CVRPInstance:
    """Экземпляр задачи CVRP."""
    name: str
    dimension: int
    capacity: float
    coords: dict[int, tuple[float, float]]  # node_id -> (x, y)
    demands: dict[int, float]  # node_id -> demand (depot = 0)
    depot: int
    # Матрица расстояний EUC_2D (индексы 1..n)
    distance_matrix: dict[tuple[int, int], float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.distance_matrix:
            self._build_distance_matrix()

    def _build_distance_matrix(self) -> None:
        for i in self.coords:
            for j in self.coords:
                if i == j:
                    self.distance_matrix[i, j] = 0.0
                else:
                    xi, yi = self.coords[i]
                    xj, yj = self.coords[j]
                    self.distance_matrix[i, j] = math.sqrt((xi - xj) ** 2 + (yi - yj) ** 2)

    def dist(self, i: int, j: int) -> float:
        return self.distance_matrix[i, j]

    def customers(self) -> list[int]:
        """Список ID клиентов (без депо)."""
        return [n for n in self.coords if n != self.depot]


def _parse_explicit_lower_row(lines: list[str], dimension: int) -> dict[tuple[int, int], float]:
    """Парсит EDGE_WEIGHT_SECTION в формате LOWER_ROW (нижняя треугольная по строкам)."""
    flat: list[float] = []
    for line in lines:
        for part in line.split():
            flat.append(float(part))
    matrix: dict[tuple[int, int], float] = {}
    idx = 0
    for i in range(1, dimension + 1):
        for j in range(1, i):
            if idx < len(flat):
                matrix[i, j] = flat[idx]
                matrix[j, i] = flat[idx]
                idx += 1
        matrix[i, i] = 0.0
    return matrix


def parse_vrp(path: str | Path) -> CVRPInstance:
    """Читает файл .vrp и возвращает CVRPInstance."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    lines = [s.strip() for s in text.splitlines() if s.strip()]

    name = ""
    dimension = 0
    capacity = 0.0
    coords: dict[int, tuple[float, float]] = {}
    demands: dict[int, float] = {}
    depot = 1
    edge_weight_type = "EUC_2D"
    edge_weight_lines: list[str] = []

    section = None
    for line in lines:
        if line.startswith("NAME"):
            name = line.split(":", 1)[1].strip()
        elif line.startswith("DIMENSION"):
            dimension = int(line.split(":", 1)[1].strip())
        elif line.startswith("CAPACITY"):
            capacity = float(line.split(":", 1)[1].strip())
        elif line.startswith("EDGE_WEIGHT_TYPE"):
            edge_weight_type = line.split(":", 1)[1].strip()
        elif line.startswith("NODE_COORD_SECTION"):
            section = "coords"
            continue
        elif line.startswith("EDGE_WEIGHT_SECTION"):
            section = "edge"
            continue
        elif line.startswith("DEMAND_SECTION"):
            section = "demand"
            continue
        elif line.startswith("DEPOT_SECTION"):
            section = "depot"
            continue
        elif line == "EOF":
            break

        if section == "coords":
            parts = line.split()
            if len(parts) >= 3:
                nid = int(parts[0])
                x, y = float(parts[1]), float(parts[2])
                coords[nid] = (x, y)
        elif section == "edge":
            edge_weight_lines.append(line)
        elif section == "demand":
            parts = line.split()
            if len(parts) >= 2:
                nid = int(parts[0])
                demands[nid] = float(parts[1])
        elif section == "depot":
            parts = line.split()
            if parts and parts[0] != "-1":
                depot = int(parts[0])

    # Для EXPLICIT нет координат — создаём фиктивные для dimension 1..n
    if not coords and dimension > 0:
        for i in range(1, dimension + 1):
            coords[i] = (0.0, 0.0)

    inst = CVRPInstance(
        name=name,
        dimension=dimension,
        capacity=capacity,
        coords=coords,
        demands=demands,
        depot=depot,
    )
    if edge_weight_type == "EXPLICIT" and edge_weight_lines:
        inst.distance_matrix = _parse_explicit_lower_row(edge_weight_lines, dimension)
    else:
        inst._build_distance_matrix()
    return inst


def parse_sol(path: str | Path) -> tuple[list[list[int]], float]:
    """
    Читает файл .sol. Возвращает (routes, cost).
    routes: список маршрутов; каждый маршрут — список ID вершин (депо может быть в списке).
    """
    path = Path(path)
    if not path.exists():
        return [], 0.0
    text = path.read_text(encoding="utf-8")
    routes: list[list[int]] = []
    cost = 0.0
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("Route #"):
            # Route #1: 21 31 19 17 13 7 26
            idx = line.find(":")
            if idx != -1:
                rest = line[idx + 1 :].strip()
                nodes = [int(x) for x in rest.split()]
                routes.append(nodes)
        elif line.startswith("Cost "):
            cost = float(line.split()[1])
    return routes, cost


def get_optimal_from_sol(sol_path: str | Path) -> float | None:
    """Возвращает оптимальное значение cost из .sol или None."""
    _, cost = parse_sol(sol_path)
    return cost if cost > 0 else None


def get_optimal_from_comment(vrp_path: str | Path) -> float | None:
    """Пытается извлечь оптимальное значение из COMMENT в .vrp."""
    text = Path(vrp_path).read_text(encoding="utf-8")
    m = re.search(r"Optimal value:\s*(\d+(?:\.\d+)?)", text, re.IGNORECASE)
    if m:
        return float(m.group(1))
    return None


def discover_instances(data_dir: str | Path) -> list[tuple[Path, Path | None, str]]:
    """
    Находит все .vrp в data_dir (и в подпапках A, B, E).
    Возвращает список (path_vrp, path_sol или None, set_name).
    """
    data_dir = Path(data_dir)
    out: list[tuple[Path, Path | None, str]] = []
    for sub in ("A", "B", "E"):
        folder = data_dir / sub
        if not folder.is_dir():
            continue
        for vrp_path in sorted(folder.glob("*.vrp")):
            sol_path = vrp_path.with_suffix(".sol")
            if not sol_path.exists():
                sol_path = None
            out.append((vrp_path, sol_path, sub))
    return out

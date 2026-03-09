"""
Simulated Annealing для CVRP.
Решение: список маршрутов; каждый маршрут — список ID клиентов (депо в начале и конце не хранится).
"""
from __future__ import annotations
import random
import math
import time
from dataclasses import dataclass, field
from typing import Callable

from vrp_io import CVRPInstance


@dataclass
class SolverParams:
    """Параметры алгоритма и критерий остановки (SA)."""
    seed: int = 42
    initial_temperature: float = 500.0
    cooling_rate: float = 0.9995
    min_temperature: float = 0.01
    max_iterations: int = 50_000
    max_time_seconds: float = 60.0
    max_iterations_no_improve: int = 5_000


@dataclass
class ILSParams:
    """Параметры Iterated Local Search (целевое отклонение ≤10%)."""
    seed: int = 42
    max_time_seconds: float = 120.0
    max_iters: int = 200
    perturb_strength: int = 4
    accept_worse_prob: float = 0.0


def route_cost(instance: CVRPInstance, route: list[int]) -> float:
    """Стоимость одного маршрута: depot -> ... -> depot."""
    if not route:
        return 0.0
    d = instance.depot
    c = instance.dist(d, route[0])
    for i in range(len(route) - 1):
        c += instance.dist(route[i], route[i + 1])
    c += instance.dist(route[-1], d)
    return c


def route_demand(instance: CVRPInstance, route: list[int]) -> float:
    return sum(instance.demands.get(n, 0) for n in route)


def solution_cost(instance: CVRPInstance, routes: list[list[int]]) -> float:
    return sum(route_cost(instance, r) for r in routes)


def is_feasible(instance: CVRPInstance, routes: list[list[int]]) -> bool:
    for r in routes:
        if route_demand(instance, r) > instance.capacity + 1e-6:
            return False
    return True


def greedy_initial_solution(instance: CVRPInstance, rng: random.Random) -> list[list[int]]:
    """
    Nearest-neighbor по маршрутам: пока есть неприписанные клиенты,
    начинаем новый маршрут с ближайшего к депо, затем повторяем «ближайший допустимый» до заполнения.
    """
    depot = instance.depot
    unvisited = set(instance.customers())
    routes: list[list[int]] = []

    while unvisited:
        current_route: list[int] = []
        load = 0.0
        # Старт: ближайший к депо неприписанный клиент
        best = min(unvisited, key=lambda c: instance.dist(depot, c))
        current_route.append(best)
        load += instance.demands[best]
        unvisited.discard(best)

        while unvisited:
            last = current_route[-1]
            # Ближайший допустимый по вместимости
            feasible = [c for c in unvisited if load + instance.demands[c] <= instance.capacity]
            if not feasible:
                break
            next_c = min(feasible, key=lambda c: instance.dist(last, c))
            current_route.append(next_c)
            load += instance.demands[next_c]
            unvisited.discard(next_c)

        routes.append(current_route)

    return routes


def savings_initial_solution(instance: CVRPInstance, rng: random.Random) -> list[list[int]]:
    """
    Clarke–Wright savings: начально каждый клиент — отдельный маршрут;
    пары с максимальной экономией объединяем, если вместимость не нарушается.
    """
    depot = instance.depot
    customers = instance.customers()
    routes: list[list[int]] = [[c] for c in customers]

    def load(r: list[int]) -> float:
        return sum(instance.demands[x] for x in r)

    # savings s(i,j) = d(depot,i) + d(depot,j) - d(i,j)
    savings_list: list[tuple[float, int, int]] = []
    for i in range(len(customers)):
        for j in range(i + 1, len(customers)):
            a, b = customers[i], customers[j]
            s = instance.dist(depot, a) + instance.dist(depot, b) - instance.dist(a, b)
            savings_list.append((s, a, b))
    savings_list.sort(key=lambda x: -x[0])

    for _, a, b in savings_list:
        ri = next((i for i, r in enumerate(routes) if a in r), None)
        rj = next((i for i, r in enumerate(routes) if b in r), None)
        if ri is None or rj is None or ri == rj:
            continue
        ra, rb = routes[ri], routes[rj]
        if load(ra) + load(rb) > instance.capacity + 1e-6:
            continue
        if ra[-1] == a and rb[0] == b:
            new_route = ra + rb
        elif ra[-1] == b and rb[0] == a:
            new_route = ra + rb
        elif ra[0] == a and rb[-1] == b:
            new_route = rb + ra
        elif ra[0] == b and rb[-1] == a:
            new_route = rb + ra
        else:
            continue
        routes[ri] = new_route
        routes.pop(rj)

    return [r for r in routes if r]


def two_opt_route(route: list[int], i: int, j: int) -> list[int]:
    """Разворот сегмента route[i:j+1]."""
    return route[:i] + route[i : j + 1][::-1] + route[j + 1 :]


def local_search_2opt(instance: CVRPInstance, routes: list[list[int]]) -> list[list[int]]:
    """Полный 2-opt по каждому маршруту до сходимости."""
    routes = [list(r) for r in routes]
    for ri in range(len(routes)):
        r = routes[ri]
        if len(r) < 2:
            continue
        improved = True
        while improved:
            improved = False
            for i in range(len(r) - 1):
                for j in range(i + 2, len(r)):
                    new_r = two_opt_route(r, i, j)
                    if route_cost(instance, new_r) < route_cost(instance, r):
                        r = new_r
                        routes[ri] = r
                        improved = True
                        break
                if improved:
                    break
    return routes


def local_search_relocate(instance: CVRPInstance, routes: list[list[int]]) -> list[list[int]]:
    """Повторяем проход: ищем улучшающее перемещение клиента, применяем, пока есть улучшения."""
    routes = [list(r) for r in routes]
    while True:
        improved = False
        for ri in range(len(routes)):
            for ci in range(len(routes[ri])):
                c = routes[ri][ci]
                load_c = instance.demands[c]
                without = routes[ri][:ci] + routes[ri][ci + 1 :]
                cost_ri_new = route_cost(instance, without) if without else 0.0
                for rj in range(len(routes)):
                    if rj == ri:
                        continue
                    if route_demand(instance, routes[rj]) + load_c > instance.capacity:
                        continue
                    for pos in range(len(routes[rj]) + 1):
                        new_rj = routes[rj][:pos] + [c] + routes[rj][pos:]
                        cost_rj_new = route_cost(instance, new_rj)
                        delta = cost_rj_new - route_cost(instance, routes[rj]) + cost_ri_new - route_cost(instance, routes[ri])
                        if delta < -1e-9:
                            routes[ri] = without
                            routes[rj] = new_rj
                            if not routes[ri]:
                                routes.pop(ri)
                            improved = True
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break
        if not improved:
            break
    return [r for r in routes if r]


def local_search(instance: CVRPInstance, routes: list[list[int]], max_pass: int = 2, max_relocate_iters: int = 50) -> list[list[int]]:
    """Чередуем 2-opt и relocate до сходимости, макс. max_pass пар и макс. max_relocate_iters шагов relocate подряд."""
    current = [list(r) for r in routes]
    for _ in range(max_pass):
        current = local_search_2opt(instance, current)
        for _ in range(max_relocate_iters):
            next_routes = local_search_relocate_one_pass(instance, current)
            if solution_cost(instance, next_routes) >= solution_cost(instance, current) - 1e-9:
                break
            current = next_routes
    return current


def local_search_relocate_one_pass(instance: CVRPInstance, routes: list[list[int]]) -> list[list[int]]:
    """Один проход relocate: одно улучшающее перемещение."""
    routes = [list(r) for r in routes]
    for ri in range(len(routes)):
        for ci in range(len(routes[ri])):
            c = routes[ri][ci]
            load_c = instance.demands[c]
            without = routes[ri][:ci] + routes[ri][ci + 1 :]
            cost_ri_new = route_cost(instance, without) if without else 0.0
            for rj in range(len(routes)):
                if rj == ri:
                    continue
                if route_demand(instance, routes[rj]) + load_c > instance.capacity:
                    continue
                for pos in range(len(routes[rj]) + 1):
                    new_rj = routes[rj][:pos] + [c] + routes[rj][pos:]
                    cost_rj_new = route_cost(instance, new_rj)
                    delta = cost_rj_new - route_cost(instance, routes[rj]) + cost_ri_new - route_cost(instance, routes[ri])
                    if delta < -1e-9:
                        routes[ri] = without
                        routes[rj] = new_rj
                        if not routes[ri]:
                            routes.pop(ri)
                        return [r for r in routes if r]
    return [r for r in routes if r]


def local_search_full(instance: CVRPInstance, routes: list[list[int]]) -> list[list[int]]:
    """Локальный поиск до сходимости: чередуем 2-opt и relocate, пока есть улучшения."""
    current = [list(r) for r in routes]
    while True:
        prev_cost = solution_cost(instance, current)
        current = local_search_2opt(instance, current)
        current = local_search_relocate(instance, current)
        if solution_cost(instance, current) >= prev_cost - 1e-9:
            break
    return current


def perturb(instance: CVRPInstance, routes: list[list[int]], strength: int, rng: random.Random) -> list[list[int]]:
    """Возмущение: извлекаем strength клиентов и вставляем обратно best-insertion."""
    routes = [list(r) for r in routes]
    if not routes:
        return routes
    extracted: list[int] = []
    for _ in range(min(strength, sum(len(r) for r in routes))):
        ri = rng.randint(0, len(routes) - 1)
        if not routes[ri]:
            routes = [r for r in routes if r]
            if not routes:
                break
            ri = ri % len(routes)
        ci = rng.randint(0, len(routes[ri]) - 1)
        extracted.append(routes[ri].pop(ci))
        if not routes[ri]:
            routes.pop(ri)
    routes = [r for r in routes if r]
    # Best insertion для каждого извлечённого
    for c in extracted:
        load_c = instance.demands[c]
        best_cost_delta = float("inf")
        best_ri, best_pos = -1, -1
        for ri in range(len(routes)):
            if route_demand(instance, routes[ri]) + load_c > instance.capacity + 1e-6:
                continue
            for pos in range(len(routes[ri]) + 1):
                new_r = routes[ri][:pos] + [c] + routes[ri][pos:]
                delta = route_cost(instance, new_r) - route_cost(instance, routes[ri])
                if delta < best_cost_delta:
                    best_cost_delta = delta
                    best_ri, best_pos = ri, pos
        if best_ri >= 0:
            routes[best_ri].insert(best_pos, c)
        else:
            routes.append([c])
    return routes


def iterated_local_search(
    instance: CVRPInstance,
    params: ILSParams,
) -> tuple[list[list[int]], float, dict]:
    """
    Iterated Local Search: начальное решение (Clarke–Wright) → локальный поиск →
    цикл: возмущение → локальный поиск; сохраняем лучшее решение.
    Возвращает (best_routes, best_cost, info_dict).
    """
    rng = random.Random(params.seed)
    current = savings_initial_solution(instance, rng)
    current = local_search_full(instance, current)
    current_cost = solution_cost(instance, current)
    best = [list(r) for r in current]
    best_cost = current_cost
    start_time = time.perf_counter()
    iters = 0

    while iters < params.max_iters and (time.perf_counter() - start_time) < params.max_time_seconds:
        current = perturb(instance, best, params.perturb_strength, rng)
        current = local_search_full(instance, current)
        current_cost = solution_cost(instance, current)
        if current_cost < best_cost:
            best = [list(r) for r in current]
            best_cost = current_cost
        elif params.accept_worse_prob > 0 and rng.random() < params.accept_worse_prob:
            best = [list(r) for r in current]
            best_cost = current_cost
        iters += 1

    elapsed = time.perf_counter() - start_time
    return best, best_cost, {"iterations": iters, "time_seconds": elapsed}


def relocate_move(
    instance: CVRPInstance,
    routes: list[list[int]],
    rng: random.Random,
) -> list[list[int]] | None:
    """Перемещение одного клиента из одного маршрута в другой (или новый)."""
    if not routes:
        return None
    routes = [list(r) for r in routes]
    ri = rng.randint(0, len(routes) - 1)
    if not routes[ri]:
        return None
    ci = rng.randint(0, len(routes[ri]) - 1)
    customer = routes[ri].pop(ci)
    if not routes[ri]:
        routes.pop(ri)
    # Вставить в случайный маршрут в случайную позицию
    if not routes:
        routes = [[customer]]
        return routes if is_feasible(instance, routes) else None
    rj = rng.randint(0, len(routes) - 1)
    pos = rng.randint(0, len(routes[rj]))
    routes[rj].insert(pos, customer)
    if is_feasible(instance, routes):
        return routes
    return None


def two_opt_move(
    instance: CVRPInstance,
    routes: list[list[int]],
    rng: random.Random,
) -> list[list[int]] | None:
    """2-opt внутри одного маршрута."""
    if not routes:
        return None
    routes = [list(r) for r in routes]
    ri = rng.randint(0, len(routes) - 1)
    r = routes[ri]
    if len(r) < 2:
        return routes
    i = rng.randint(0, len(r) - 2)
    j = rng.randint(i + 1, len(r) - 1)
    routes[ri] = two_opt_route(r, i, j)
    return routes


def exchange_move(
    instance: CVRPInstance,
    routes: list[list[int]],
    rng: random.Random,
) -> list[list[int]] | None:
    """Обмен двух клиентов между двумя маршрутами."""
    if len(routes) < 2:
        return None
    routes = [list(r) for r in routes]
    ri, rj = rng.sample(range(len(routes)), 2)
    if not routes[ri] or not routes[rj]:
        return None
    i = rng.randint(0, len(routes[ri]) - 1)
    j = rng.randint(0, len(routes[rj]) - 1)
    routes[ri][i], routes[rj][j] = routes[rj][j], routes[ri][i]
    if is_feasible(instance, routes):
        return routes
    return None


def simulated_annealing(
    instance: CVRPInstance,
    params: SolverParams,
    progress_callback: Callable[[int, float, float], None] | None = None,
) -> tuple[list[list[int]], float, dict]:
    """
    Запуск Simulated Annealing.
    Возвращает (best_routes, best_cost, info_dict).
    """
    rng = random.Random(params.seed)
    current = greedy_initial_solution(instance, rng)
    current = local_search(instance, current, max_pass=2)
    current_cost = solution_cost(instance, current)
    best = [list(r) for r in current]
    best_cost = current_cost

    T = params.initial_temperature
    iter_count = 0
    iter_no_improve = 0
    start_time = time.perf_counter()
    moves = [relocate_move, two_opt_move, exchange_move]

    while True:
        if T < params.min_temperature:
            break
        if iter_count >= params.max_iterations:
            break
        if time.perf_counter() - start_time >= params.max_time_seconds:
            break
        if iter_no_improve >= params.max_iterations_no_improve:
            break

        move_fn = rng.choice(moves)
        new_routes = move_fn(instance, current, rng)
        if new_routes is None:
            iter_count += 1
            continue

        new_cost = solution_cost(instance, new_routes)
        delta = new_cost - current_cost

        if delta <= 0 or rng.random() < math.exp(-delta / T):
            current = new_routes
            current_cost = new_cost
            if current_cost < best_cost:
                best = [list(r) for r in current]
                best_cost = current_cost
                iter_no_improve = 0
        iter_no_improve += 1
        iter_count += 1
        T *= params.cooling_rate

        if progress_callback and iter_count % 1000 == 0:
            progress_callback(iter_count, best_cost, T)

    # Финальное улучшение локальным поиском (ограничено по времени)
    best = local_search(instance, best, max_pass=1, max_relocate_iters=30)
    best_cost = solution_cost(instance, best)
    elapsed = time.perf_counter() - start_time
    return best, best_cost, {
        "iterations": iter_count,
        "time_seconds": elapsed,
        "final_temperature": T,
    }

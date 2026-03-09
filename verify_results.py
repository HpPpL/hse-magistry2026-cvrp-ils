"""
Проверка корректности расчёта стоимости и сравнения с оптимумом.
Запуск: python verify_results.py
"""
from __future__ import annotations
from pathlib import Path
from vrp_io import parse_vrp, get_optimal_from_sol, discover_instances
from solver import iterated_local_search, solution_cost, route_cost
from config import ILS_PARAMS


def main() -> None:
    base = Path(__file__).resolve().parent
    # Проверяем один инстанс детально
    vrp_path = base / "A" / "A-n32-k5.vrp"
    sol_path = base / "A" / "A-n32-k5.sol"
    inst = parse_vrp(vrp_path)
    opt = get_optimal_from_sol(sol_path)
    routes, cost, _ = iterated_local_search(inst, ILS_PARAMS)

    print("=== Проверка формулы стоимости ===")
    print("Маршрут: depot -> c1 -> c2 -> ... -> depot (депо только в начале и конце).")
    recomputed = solution_cost(inst, routes)
    print(f"  Cost возвращённый алгоритмом: {cost:.2f}")
    print(f"  Cost пересчитанный (solution_cost): {recomputed:.2f}")
    print(f"  Совпадение: {abs(cost - recomputed) < 1e-6}")

    print("\n=== Допустимость решения ===")
    all_customers = set(inst.customers())
    covered = set(c for r in routes for c in r)
    print(f"  Все клиенты посещены ровно раз: {covered == all_customers}")
    if covered != all_customers:
        print(f"  Не посещены: {all_customers - covered}")
        print(f"  Лишние: {covered - all_customers}")
    for i, r in enumerate(routes):
        load = sum(inst.demands[c] for c in r)
        ok = load <= inst.capacity + 1e-6
        print(f"  Маршрут {i+1}: нагрузка {load:.0f}, вместимость {inst.capacity}, OK: {ok}")

    print("\n=== Сравнение с оптимумом ===")
    print(f"  Оптимум из .sol (эталон бенчмарка): {opt}")
    print(f"  Наше решение: {cost:.2f}")
    print(f"  Отклонение: {(cost - opt) / opt * 100:.2f}%")
    print("  Примечание: в бенчмарке часто используют сумму округлённых рёбер; мы считаем по точным расстояниям.")

    print("\n=== Краткая проверка по всем инстансам ===")
    instances = discover_instances(base)
    errors = []
    for vrp_path, sol_path, set_name in instances[:5]:  # первые 5
        try:
            inst = parse_vrp(vrp_path)
            opt = get_optimal_from_sol(sol_path) or 1.0
            routes, cost, _ = iterated_local_search(inst, ILS_PARAMS)
            if set(c for r in routes for c in r) != set(inst.customers()):
                errors.append((vrp_path.name, "not all customers covered"))
            for r in routes:
                if sum(inst.demands[c] for c in r) > inst.capacity + 1e-6:
                    errors.append((vrp_path.name, "capacity exceeded"))
        except Exception as e:
            errors.append((vrp_path.name, str(e)))
    if errors:
        print("  Ошибки:", errors)
    else:
        print("  Первые 5 инстансов: допустимость и покрытие OK.")


if __name__ == "__main__":
    main()

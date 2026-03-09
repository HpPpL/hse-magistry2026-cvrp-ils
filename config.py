"""
Параметры алгоритма и критерии остановки.
ILS — целевое среднее отклонение ≤10%.
"""
from solver import SolverParams, ILSParams

# Simulated Annealing (альтернатива)
DEFAULT_PARAMS = SolverParams(
    seed=42,
    initial_temperature=800.0,
    cooling_rate=0.9998,
    min_temperature=0.01,
    max_iterations=150_000,
    max_time_seconds=90.0,
    max_iterations_no_improve=10_000,
)

# Iterated Local Search — основной солвер (цель ≤10%)
ILS_PARAMS = ILSParams(
    seed=42,
    max_time_seconds=60.0,
    max_iters=150,
    perturb_strength=5,
    accept_worse_prob=0.0,
)

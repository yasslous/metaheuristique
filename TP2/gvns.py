import sys
import os
import time
import random

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
tp2_dir = os.path.dirname(os.path.abspath(__file__))

for path in (parent_dir, tp2_dir):
    if path not in sys.path:
        sys.path.append(path)

from read_instances import load_wt100_instances
from objective_function import calculate_total_weighted_tardiness
from hill_climbing import get_initial_solution_from_tp1
from vnd import vnd


def shake_solution(solution, k):
    """
    Phase de Shaking (perturbation) d'intensité croissante k :
    - k = 1 : 1 mouvement aléatoire 'exchange' (permutation adjacente)
    - k = 2 : 1 mouvement aléatoire 'swap' (échange de deux tâches)
    - k = 3 : 1 mouvement aléatoire 'insert' (déplacement d'une tâche)
    - k >= 4 : (k - 2) mouvements aléatoires 'insert' consécutifs
    """
    s = list(solution)
    n = len(s)
    if n < 2:
        return s

    if k == 1:
        i = random.randint(0, n - 2)
        s[i], s[i + 1] = s[i + 1], s[i]
    elif k == 2:
        i, j = random.sample(range(n), 2)
        s[i], s[j] = s[j], s[i]
    else:
        nb_inserts = 1 if k == 3 else (k - 2)
        for _ in range(nb_inserts):
            i, j = random.sample(range(n), 2)
            job = s.pop(i)
            s.insert(j, job)

    return s


def gvns(
    instance,
    init="wmdd",
    k_max=4,
    max_iter=15,
    vnd_order=None,
    vnd_strategy="fixed",
    vnd_select="first",
    seed=None,
):
    """
    General Variable Neighborhood Search (GVNS) pour le problème SMTWTP.

    Paramètres :
    - init         : 'rnd' (aléatoire) ou 'wmdd' (gloutonne du TP1)
    - k_max        : Nombre de structures de voisinage pour le Shaking (défaut : 4)
    - max_iter     : Nombre d'itérations externes GVNS (cycles complets)
    - vnd_order    : Ordre des voisinages dans le VND interne
    - vnd_strategy : 'fixed' ou 'random' (RVND) pour le VND interne
    - vnd_select   : 'first' (recommandé pour la vitesse) ou 'best'
    - seed         : Graine aléatoire pour la reproductibilité
    """
    if seed is not None:
        random.seed(seed)

    if vnd_order is None:
        vnd_order = ["exchange", "swap", "insert"]

    start_time = time.perf_counter()

    # 1. Solution initiale + première descente VND pour partir d'un optimum local
    init_sol = get_initial_solution_from_tp1(init, instance, seed=seed)
    initial_cost = calculate_total_weighted_tardiness(init_sol, instance)

    vnd_res = vnd(
        instance,
        order=vnd_order,
        strategy=vnd_strategy,
        select=vnd_select,
        seed=None,  # Ne pas réinitialiser la graine à l'intérieur de la boucle
        initial_sol=init_sol,
    )
    best_sol = vnd_res["solution"]
    best_cost = vnd_res["final_cost"]
    total_vnd_calls = 1

    # 2. Boucle principale GVNS (Shaking -> VND -> Move or Not)
    for _ in range(max_iter):
        k = 1
        while k <= k_max:
            # a) Shaking
            shaken_sol = shake_solution(best_sol, k)

            # b) Recherche locale via VND
            local_res = vnd(
                instance,
                order=vnd_order,
                strategy=vnd_strategy,
                select=vnd_select,
                seed=None,
                initial_sol=shaken_sol,
            )
            total_vnd_calls += 1
            candidate_sol = local_res["solution"]
            candidate_cost = local_res["final_cost"]

            # c) Move or Not
            if candidate_cost < best_cost:
                best_sol = candidate_sol
                best_cost = candidate_cost
                k = 1  # Retour à la plus petite perturbation (intensification)
            else:
                k += 1  # Augmentation de l'intensité de perturbation (diversification)

    elapsed_time = time.perf_counter() - start_time

    return {
        "solution": best_sol,
        "initial_cost": initial_cost,
        "final_cost": best_cost,
        "time": elapsed_time,
        "vnd_calls": total_vnd_calls,
    }


# --- TEST RAPIDE SUR L'INSTANCE #1 ---
if __name__ == "__main__":
    txt_path = os.path.join(parent_dir, "wt100.txt")
    instances = load_wt100_instances(txt_path)
    inst = instances[0]

    print(f"=== Test rapide GVNS sur Instance #{inst['id']} ===\n")
    configs = [
        ("GVNS (init=rnd, VND fixe)",  dict(init="rnd",  vnd_strategy="fixed",  max_iter=15)),
        ("GVNS (init=wmdd, VND fixe)", dict(init="wmdd", vnd_strategy="fixed",  max_iter=15)),
        ("GVNS (init=wmdd, RVND)",     dict(init="wmdd", vnd_strategy="random", max_iter=15)),
    ]

    for label, params in configs:
        res = gvns(inst, k_max=4, vnd_select="first", seed=42, **params)
        print(f"{label:<30} | Init: {res['initial_cost']:>8} -> Final: {res['final_cost']:>8} | Appels VND: {res['vnd_calls']:>3} | Temps: {res['time']:.4f}s")
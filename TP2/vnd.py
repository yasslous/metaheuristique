import sys
import os
import time
import random

# Accès à la racine du projet et au dossier TP2
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
tp2_dir = os.path.dirname(os.path.abspath(__file__))

for path in (parent_dir, tp2_dir):
    if path not in sys.path:
        sys.path.append(path)

from read_instances import load_wt100_instances
from objective_function import calculate_total_weighted_tardiness
from neighborhoods import get_neighborhood_generator
from hill_climbing import (
    select_first_improvement,
    select_best_improvement,
    get_initial_solution_from_tp1,
)


def vnd(
    instance,
    order=None,
    strategy="fixed",
    select="first",
    init="wmdd",
    max_iter_per_nh=None,
    seed=None,
    initial_sol=None,
):
    """
    Variable Neighborhood Descent (VND) pour le problème SMTWTP.

    Paramètres :
    - order           : Liste ordonnée des voisinages, ex:
                        ['exchange', 'swap', 'insert'] ou ['exchange', 'insert', 'swap']
    - strategy        : 'fixed' (ordre déterministe) ou 'random' (RVND : choix aléatoire)
    - select          : 'first' (First Improvement) ou 'best' (Best Improvement)
    - init            : 'rnd' (aléatoire) ou 'wmdd' (gloutonne du TP1)
    - max_iter_per_nh : Nombre max d'itérations consécutives autorisées dans un même
                        voisinage avant de basculer (None = jusqu'à l'optimum local)
    - seed            : Graine aléatoire pour la reproductibilité
    """
    if seed is not None:
        random.seed(seed)

    if order is None:
        order = ["exchange", "swap", "insert"]

    start_time = time.perf_counter()

    # 1. Solution initiale (réutilisation directe du TP1)
    current_sol = get_initial_solution_from_tp1(init, instance, seed=seed)
    current_cost = calculate_total_weighted_tardiness(current_sol, instance)
    initial_cost = current_cost

    # 2. Stratégie de sélection d'un voisin
    step_fn = select_first_improvement if select == "first" else select_best_improvement
    nh_generators = {name: get_neighborhood_generator(name) for name in order}

    total_iterations = 0

    # ==========================================================================
    # VARIANTE A : VND À ORDRE FIXE (ex: exchange -> swap -> insert)
    # ==========================================================================
    if strategy == "fixed":
        k = 0
        while k < len(order):
            nh_name = order[k]
            nh_fn = nh_generators[nh_name]

            steps_in_nh = 0
            improved_in_this_visit = False

            while True:
                # Vérification du plafond d'itérations par voisinage si défini
                if max_iter_per_nh is not None and steps_in_nh >= max_iter_per_nh:
                    break

                new_sol, new_cost, improved = step_fn(
                    current_sol, current_cost, nh_fn, instance
                )
                if improved:
                    current_sol = new_sol
                    current_cost = new_cost
                    steps_in_nh += 1
                    total_iterations += 1
                    improved_in_this_visit = True

                    # En VND standard (max_iter_per_nh is None), dès qu'un voisinage
                    # d'ordre supérieur (k > 0) améliore la solution, on repart
                    # immédiatement au premier voisinage (k = 0, le moins coûteux).
                    if max_iter_per_nh is None and k > 0:
                        break
                else:
                    break

            if improved_in_this_visit:
                # Si on était sur le 1er voisinage (k=0) mais bloqué par max_iter_per_nh,
                # on passe au voisinage suivant pour diversifier ; sinon retour à k=0.
                if k == 0 and max_iter_per_nh is not None and steps_in_nh >= max_iter_per_nh:
                    k = 1
                else:
                    k = 0
            else:
                k += 1

    # ==========================================================================
    # VARIANTE B : RVND (CHOIX ALÉATOIRE DES VOISINAGES)
    # ==========================================================================
    elif strategy == "random":
        untried = list(order)
        random.shuffle(untried)

        while untried:
            nh_name = untried.pop(0)
            nh_fn = nh_generators[nh_name]

            steps_in_nh = 0
            improved_in_this_visit = False

            while True:
                if max_iter_per_nh is not None and steps_in_nh >= max_iter_per_nh:
                    break

                new_sol, new_cost, improved = step_fn(
                    current_sol, current_cost, nh_fn, instance
                )
                if improved:
                    current_sol = new_sol
                    current_cost = new_cost
                    steps_in_nh += 1
                    total_iterations += 1
                    improved_in_this_visit = True
                    if max_iter_per_nh is None:
                        break
                else:
                    break

            if improved_in_this_visit:
                # Dès qu'une amélioration est trouvée, tous les voisinages redeviennent
                # disponibles dans un nouvel ordre aléatoire
                untried = list(order)
                random.shuffle(untried)
    else:
        raise ValueError(f"Stratégie VND inconnue : '{strategy}'. Choix : ['fixed', 'random']")

    elapsed_time = time.perf_counter() - start_time

    return {
        "solution": current_sol,
        "initial_cost": initial_cost,
        "final_cost": current_cost,
        "time": elapsed_time,
        "iterations": total_iterations,
    }


# --- TEST RAPIDE SUR L'INSTANCE #1 ---
if __name__ == "__main__":
    txt_path = os.path.join(parent_dir, "wt100.txt")
    instances = load_wt100_instances(txt_path)
    inst = instances[0]

    print(f"=== Test rapide des variantes VND sur Instance #{inst['id']} ===\n")
    configs = [
        ("VND [exch->swap->ins] (rnd)", dict(order=["exchange", "swap", "insert"], strategy="fixed", init="rnd")),
        ("VND [exch->swap->ins] (wmdd)", dict(order=["exchange", "swap", "insert"], strategy="fixed", init="wmdd")),
        ("VND [exch->ins->swap] (rnd)", dict(order=["exchange", "insert", "swap"], strategy="fixed", init="rnd")),
        ("VND [exch->ins->swap] (wmdd)", dict(order=["exchange", "insert", "swap"], strategy="fixed", init="wmdd")),
        ("RVND Aléatoire (rnd)", dict(order=["exchange", "swap", "insert"], strategy="random", init="rnd")),
        ("RVND Aléatoire (wmdd)", dict(order=["exchange", "swap", "insert"], strategy="random", init="wmdd")),
        ("VND MaxIter=5 (wmdd)", dict(order=["exchange", "swap", "insert"], strategy="fixed", init="wmdd", max_iter_per_nh=5)),
    ]

    for label, params in configs:
        res = vnd(inst, select="first", seed=42, **params)
        print(f"{label:<32} | Init: {res['initial_cost']:>8} -> Final: {res['final_cost']:>8} | Iter: {res['iterations']:>3} | Temps: {res['time']:.4f}s")
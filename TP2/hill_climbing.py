import sys
import os
import time
import random
import argparse

# 1. Ajout de la racine du projet et du dossier TP1 au chemin Python
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
tp1_dir = os.path.join(parent_dir, 'TP1')

for path in (parent_dir, tp1_dir):
    if path not in sys.path:
        sys.path.append(path)

# Importation des modules centralisés (racine)
from read_instances import load_wt100_instances
from objective_function import calculate_total_weighted_tardiness

# Importation directe de vos fonctions déjà codées dans TP1 !
from TP1.random_sol import generate_random_solution
from TP1.edd import generate_edd_solution
from TP1.wmdd import generate_wmdd_solution

# Importation des voisinages (TP2)
from neighborhoods import get_neighborhood_generator


# ==============================================================================
# 1. STRATÉGIES DE SÉLECTION (FIRST & BEST IMPROVEMENT)
# ==============================================================================

def select_first_improvement(current_sol, current_cost, neighborhood_fn, instance):
    for neighbor in neighborhood_fn(current_sol, shuffle=True):
        neighbor_cost = calculate_total_weighted_tardiness(neighbor, instance)
        if neighbor_cost < current_cost:
            return neighbor, neighbor_cost, True
    return current_sol, current_cost, False


def select_best_improvement(current_sol, current_cost, neighborhood_fn, instance):
    best_neighbor = current_sol
    best_cost = current_cost
    improved = False

    for neighbor in neighborhood_fn(current_sol, shuffle=False):
        neighbor_cost = calculate_total_weighted_tardiness(neighbor, instance)
        if neighbor_cost < best_cost:
            best_neighbor = neighbor
            best_cost = neighbor_cost
            improved = True

    return best_neighbor, best_cost, improved


# ==============================================================================
# 2. APPEL AUX GÉNÉRATEURS DU TP1 (RND, EDD, WMDD)
# ==============================================================================

def get_initial_solution_from_tp1(init_type, instance, seed=None):
    """
    Réutilise directement les heuristiques implémentées dans le dossier TP1.
    """
    if init_type == "rnd":
        return generate_random_solution(instance["num_jobs"], seed=seed)
    elif init_type == "edd":
        return generate_edd_solution(instance)
    elif init_type in ("wmdd", "mdd"):
        # Appelle votre heuristique WMDD du TP1
        return generate_wmdd_solution(instance)
    else:
        raise ValueError(f"Initialisation inconnue '{init_type}'. Choix : ['rnd', 'edd', 'wmdd']")


# ==============================================================================
# 3. ALGORITHME HILL CLIMBING (18 CONFIGURATIONS)
# ==============================================================================

def hill_climbing(instance, select="first", voisinage="insert", init="rnd", seed=None):
    if seed is not None:
        random.seed(seed)

    start_time = time.perf_counter()

    # 1. Solution initiale fournie par TP1
    current_sol = get_initial_solution_from_tp1(init, instance, seed=seed)
    current_cost = calculate_total_weighted_tardiness(current_sol, instance)
    initial_cost = current_cost

    # 2. Voisinage et stratégie
    neighborhood_fn = get_neighborhood_generator(voisinage)
    step_fn = select_first_improvement if select == "first" else select_best_improvement

    # 3. Descente
    iterations = 0
    while True:
        current_sol, current_cost, improved = step_fn(
            current_sol, current_cost, neighborhood_fn, instance
        )
        if not improved:
            break
        iterations += 1

    elapsed_time = time.perf_counter() - start_time

    return {
        "solution": current_sol,
        "initial_cost": initial_cost,
        "final_cost": current_cost,
        "time": elapsed_time,
        "iterations": iterations
    }


# ==============================================================================
# 4. EXÉCUTION ET TEST DES 18 CONFIGURATIONS
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hill Climbing pour SMTWTP (18 versions)")
    parser.add_argument("-select", choices=["first", "best"], help="Stratégie : first ou best")
    parser.add_argument("-voisinage", choices=["insert", "swap", "exchange"], help="Voisinage : insert, swap, exchange")
    parser.add_argument("-init", choices=["rnd", "edd", "wmdd"], help="Initialisation TP1 : rnd, edd, wmdd")
    parser.add_argument("-instance", type=int, default=1, help="Numéro de l'instance (1 à 100)")
    parser.add_argument("--test-all", action="store_true", help="Tester les 18 configurations")

    args = parser.parse_args()

    txt_path = os.path.join(parent_dir, "wt100.txt")
    instances = load_wt100_instances(txt_path)
    inst = instances[args.instance - 1]

    if args.test_all or not (args.select and args.voisinage and args.init):
        print(f"=== Test des 18 configurations Hill Climbing (Initialisations TP1) sur Instance #{inst['id']} ===\n")
        print(f"{'Select':<8} | {'Voisinage':<10} | {'Init':<6} | {'Coût Init':>12} | {'Coût Final':>12} | {'Iter':>5} | {'Temps (s)':>9}")
        print("-" * 76)

        for sel in ["first", "best"]:
            for vois in ["exchange", "swap", "insert"]:
                for ini in ["rnd", "edd", "wmdd"]:
                    res = hill_climbing(inst, select=sel, voisinage=vois, init=ini, seed=42)
                    print(f"{sel:<8} | {vois:<10} | {ini:<6} | {res['initial_cost']:>12} | {res['final_cost']:>12} | {res['iterations']:>5} | {res['time']:>9.4f}")
    else:
        res = hill_climbing(inst, select=args.select, voisinage=args.voisinage, init=args.init, seed=42)
        print(f"Configuration : -select {args.select} -voisinage {args.voisinage} -init {args.init}")
        print(f"Instance #{inst['id']} | Coût initial : {res['initial_cost']} -> Coût final : {res['final_cost']} | Temps : {res['time']:.4f}s")
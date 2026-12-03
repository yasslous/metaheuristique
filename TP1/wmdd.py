import sys
import os
import random

# 1. Accès au dossier parent pour importer load_wt100_instances
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from read_instances import load_wt100_instances


def generate_wmdd_solution(instance):
    """
    Heuristique constructive gloutonne WMDD (Weighted Modified Due Date),
    inspirée de la construction étape par étape du TSP :
    À chaque étape, on sélectionne la tâche non planifiée j qui minimise :
        WMDD_j(t) = (1 / w_j) * max(p_j, d_j - t)
    où t est l'instant de fin actuel de la machine.
    """
    num_jobs = instance["num_jobs"]
    p = instance["p"]
    w = instance["w"]
    d = instance["d"]
    
    unscheduled = set(range(num_jobs))  # Ensemble des tâches restantes à placer
    solution = []
    current_time = 0                    # Instant t actuel sur la machine
    
    while unscheduled:
        # Sélection de la meilleure tâche candidate à l'instant current_time
        best_job = min(
            unscheduled,
            key=lambda j: max(p[j], d[j] - current_time) / w[j]
        )
        
        solution.append(best_job)
        unscheduled.remove(best_job)
        current_time += p[best_job]     # Mise à jour de l'horloge t
        
    return solution


def generate_edd_solution(instance):
    """Heuristique EDD (Question 2) pour comparaison."""
    return sorted(range(instance["num_jobs"]), key=lambda j: instance["d"][j])


def generate_random_solution(num_jobs, seed=42):
    """Solution aléatoire (Question 1) pour comparaison."""
    random.seed(seed)
    sol = list(range(num_jobs))
    random.shuffle(sol)
    return sol


def is_valid_solution(solution, num_jobs):
    """Vérifie le respect des contraintes du SMWTP."""
    return len(solution) == num_jobs and set(solution) == set(range(num_jobs))


def evaluate_solution(solution, instance):
    """Calcule la fonction objectif : Total Weighted Tardiness (somme des w_j * T_j)."""
    current_time = 0
    total_weighted_tardiness = 0
    
    p = instance["p"]
    w = instance["w"]
    d = instance["d"]
    
    for job in solution:
        current_time += p[job]
        tardiness = max(0, current_time - d[job])
        total_weighted_tardiness += w[job] * tardiness
        
    return total_weighted_tardiness


# --- EXÉCUTION PRINCIPALE ---
if __name__ == "__main__":
    txt_path = os.path.join(parent_dir, "wt100.txt")
    instances = load_wt100_instances(txt_path)
    
    # Test détaillé sur l'Instance 1 (index 0)
    instance_1 = instances[0]
    n = instance_1["num_jobs"]
    
    rand_sol = generate_random_solution(n, seed=42)
    edd_sol  = generate_edd_solution(instance_1)
    wmdd_sol = generate_wmdd_solution(instance_1)
    
    rand_cost = evaluate_solution(rand_sol, instance_1)
    edd_cost  = evaluate_solution(edd_sol, instance_1)
    wmdd_cost = evaluate_solution(wmdd_sol, instance_1)
    
    print(f"=== Comparaison TP1 sur l'Instance #{instance_1['id']} ===")
    print(f"Solution WMDD valide ? : {'Oui ✅' if is_valid_solution(wmdd_sol, n) else 'Non ❌'}")
    print(f"Séquence WMDD (10 premiers) : {wmdd_sol[:10]} ...\n")
    
    print(f"1. Coût Aléatoire (Q1) : {rand_cost}")
    print(f"2. Coût EDD       (Q2) : {edd_cost}")
    print(f"3. Coût WMDD      (Q3) : {wmdd_cost}")
    
    # Calcul du gain moyen sur l'ensemble des 100 instances
    avg_edd  = sum(evaluate_solution(generate_edd_solution(inst), inst) for inst in instances) / len(instances)
    avg_wmdd = sum(evaluate_solution(generate_wmdd_solution(inst), inst) for inst in instances) / len(instances)
    
    print(f"\n=== Moyenne sur les 100 instances ===")
    print(f"Coût moyen EDD  : {avg_edd:,.2f}")
    print(f"Coût moyen WMDD : {avg_wmdd:,.2f}")
import sys
import os
import random

# 1. Accès au dossier parent (Mon_Projet/) pour importer data_loader
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from read_instances import load_wt100_instances


def generate_edd_solution(instance):
    """
    Génère une solution selon l'heuristique EDD (Earliest Due Date) :
    trie les tâches par ordre croissant de leur date d'échéance d_j.
    """
    num_jobs = instance["num_jobs"]
    due_dates = instance["d"]
    
    # Trie les indices [0, 1, ..., 99] selon due_dates[job] croissant
    solution = sorted(range(num_jobs), key=lambda job: due_dates[job])
    return solution


def generate_random_solution(num_jobs, seed=42):
    """Solution aléatoire (pour comparaison)."""
    random.seed(seed)
    sol = list(range(num_jobs))
    random.shuffle(sol)
    return sol


def is_valid_solution(solution, num_jobs):
    """Vérifie que chaque tâche est exécutée une et une seule fois."""
    return len(solution) == num_jobs and set(solution) == set(range(num_jobs))


def evaluate_solution(solution, instance):
    """Calcule le Total Weighted Tardiness (somme des w_j * T_j)."""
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
    
    # Sélection de l'Instance 1 (index 0)
    instance_1 = instances[0]
    n = instance_1["num_jobs"]
    
    # 1. Calcul de la solution selon EDD (due dates croissantes)
    edd_sol = generate_edd_solution(instance_1)
    edd_valid = is_valid_solution(edd_sol, n)
    edd_cost = evaluate_solution(edd_sol, instance_1)
    
    # 2. Comparaison avec la solution aléatoire de la question 1
    rand_sol = generate_random_solution(n, seed=42)
    rand_cost = evaluate_solution(rand_sol, instance_1)
    
    print(f"--- Résultat Question 2 (Règle EDD) : Instance #{instance_1['id']} ---")
    print(f"Solution valide ?           : {'Oui ✅' if edd_valid else 'Non ❌'}")
    print(f"Séquence EDD (10 premiers)  : {edd_sol[:10]} ...")
    print(f"Dates d'échéance associées  : {[instance_1['d'][j] for j in edd_sol[:10]]} ...")
    print(f"Coût EDD (Weighted Tardiness): {edd_cost}")
    print(f"Coût Aléatoire (Q1)         : {rand_cost}")
    
    gain = ((rand_cost - edd_cost) / rand_cost) * 100
    print(f"Amélioration par rapport à l'aléatoire : {gain:.2f} %")
import sys
import os
import random

# 1. Configuration du chemin vers le dossier parent (Mon_Projet/)
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

# Importation depuis le fichier isolé à la racine
from read_instances import load_wt100_instances


def generate_random_solution(num_jobs, seed=None):
    """
    Génère une solution aléatoire réalisable (permutation des indices 0 à num_jobs-1).
    """
    if seed is not None:
        random.seed(seed)
        
    solution = list(range(num_jobs))
    random.shuffle(solution)
    return solution


def is_valid_solution(solution, num_jobs):
    """
    Vérifie les contraintes du SMWTP :
    - Exactement num_jobs tâches planifiées
    - Chaque tâche exécutée une et une seule fois (pas de doublon)
    """
    return len(solution) == num_jobs and set(solution) == set(range(num_jobs))


def evaluate_solution(solution, instance):
    """
    Calcule la fonction objectif : Total Weighted Tardiness (somme des w_j * T_j).
    """
    current_time = 0
    total_weighted_tardiness = 0
    
    p = instance["p"]
    w = instance["w"]
    d = instance["d"]
    
    for job in solution:
        current_time += p[job]                     # Date de fin C_j
        tardiness = max(0, current_time - d[job])  # Retard T_j = max(0, C_j - d_j)
        total_weighted_tardiness += w[job] * tardiness
        
    return total_weighted_tardiness


# --- EXÉCUTION PRINCIPALE ---
if __name__ == "__main__":
    # Chemin dynamique vers wt100.txt situé dans le dossier parent
    txt_path = os.path.join(parent_dir, "wt100.txt")
    
    try:
        # Chargement des 100 instances
        instances = load_wt100_instances(txt_path)
        print(f"✅ {len(instances)} instances chargées depuis '{txt_path}'.\n")
        
        # Test sur l'Instance 1 (index 0)
        instance_1 = instances[0]
        n = instance_1["num_jobs"]
        
        # Génération d'une solution aléatoire (retirez seed=42 pour un tirage différent à chaque fois)
        random_sol = generate_random_solution(n, seed=42)
        
        # Vérification et évaluation
        valid = is_valid_solution(random_sol, n)
        cost = evaluate_solution(random_sol, instance_1)
        
        print(f"--- Résultat TP1 : Instance #{instance_1['id']} ---")
        print(f"Contraintes respectées : {'Oui ✅' if valid else 'Non ❌'}")
        print(f"Séquence (10 premiers) : {random_sol[:10]} ...")
        print(f"Coût (Total Weighted Tardiness) : {cost}")
        
    except FileNotFoundError:
        print(f"❌ Erreur : Le fichier '{txt_path}' est introuvable. Vérifiez son emplacement.")
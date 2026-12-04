def calculate_total_weighted_tardiness(solution, instance, check_validity=False):
    """
    Calcule le Total Weighted Tardiness (somme des w_j * T_j) pour une séquence donnée.
    
    Paramètres :
    - solution (list[int]) : Permutation des indices des tâches (0 à n-1).
    - instance (dict)      : Dictionnaire de l'instance contenant 'num_jobs', 'p', 'w', 'd'.
    - check_validity (bool): Si True, vérifie que la solution est une permutation valide.
    
    Retourne :
    - int : Le coût total pondéré des retards (fonction objectif à minimiser).
    """
    if check_validity:
        num_jobs = instance["num_jobs"]
        if len(solution) != num_jobs or set(solution) != set(range(num_jobs)):
            raise ValueError("Solution invalide : chaque tâche doit être exécutée une et une seule fois.")

    p = instance["p"]
    w = instance["w"]
    d = instance["d"]

    current_time = 0
    total_weighted_tardiness = 0

    for job in solution:
        current_time += p[job]                     # Date de fin C_j
        if current_time > d[job]:                  # Évite un appel max() inutile si pas de retard
            total_weighted_tardiness += w[job] * (current_time - d[job])

    return total_weighted_tardiness


def is_valid_solution(solution, num_jobs):
    """
    Vérifie si la séquence respecte toutes les contraintes du SMWTP.
    """
    return len(solution) == num_jobs and set(solution) == set(range(num_jobs))
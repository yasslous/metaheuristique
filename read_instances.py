def load_wt100_instances(file_path):
    # 1. Lire tous les entiers du fichier
    with open(file_path, 'r') as f:
        # split() découpe par tous les espaces, tabulations et sauts de ligne
        tokens = f.read().split()
    
    # Convertir chaque valeur textuelle en entier
    data = [int(x) for x in tokens]

    num_instances = 100
    num_jobs = 100
    
    # Chaque instance contient 300 entiers : 100 pour p, 100 pour w, 100 pour d
    block_size = 3 * num_jobs
    
    instances = []
    
    for i in range(num_instances):
        start = i * block_size
        
        # Extraction des sous-listes pour l'instance i
        processing_times = data[start : start + num_jobs]
        weights          = data[start + num_jobs : start + 2 * num_jobs]
        due_dates        = data[start + 2 * num_jobs : start + 3 * num_jobs]
        
        # Structure de l'instance
        instance = {
            "id": i + 1,
            "num_jobs": num_jobs,
            "p": processing_times,
            "w": weights,
            "d": due_dates,
            "jobs": list(zip(processing_times, weights, due_dates))
        }
        
        instances.append(instance)
        
    return instances

# --- TEST ---
if __name__ == "__main__":
    file_path = "wt100.txt"
    
    try:
        instances = load_wt100_instances(file_path)
        print(f"✅ {len(instances)} instances chargées avec succès.\n")
        
        # Affichage d'un aperçu de l'instance 1
        inst1 = instances[0]
        print(f"--- Instance {inst1['id']} ---")
        print(f"Durées (p) [100 premiers]: {inst1['p'][:100]}")
        print(f"Poids (w)  [100 premiers]: {inst1['w'][:100]}")
        print(f"Échéances (d) [100 premiers]: {inst1['d'][:100]}")

    except FileNotFoundError:
        print(f"Erreur : Le fichier '{file_path}' n'a pas été trouvé. Vérifiez le chemin du fichier.")
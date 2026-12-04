import random


def get_exchange_neighbors(solution, shuffle=False):
    """
    Voisinage Échange (Adjacent Swap) :
    Inter-échange deux jobs situés à des positions successives j et j+1.
    Taille du voisinage : n - 1
    """
    n = len(solution)
    indices = list(range(n - 1))
    if shuffle:
        random.shuffle(indices)

    for j in indices:
        neighbor = solution[:]  # Copie rapide de la liste
        neighbor[j], neighbor[j + 1] = neighbor[j + 1], neighbor[j]
        yield neighbor


def get_swap_neighbors(solution, shuffle=False):
    """
    Voisinage Swap :
    Inter-échange deux jobs situés aux positions i et j (avec i < j).
    Taille du voisinage : n * (n - 1) / 2
    """
    n = len(solution)
    pairs = [(i, j) for i in range(n - 1) for j in range(i + 1, n)]
    if shuffle:
        random.shuffle(pairs)

    for i, j in pairs:
        neighbor = solution[:]
        neighbor[i], neighbor[j] = neighbor[j], neighbor[i]
        yield neighbor


def get_insert_neighbors(solution, shuffle=False):
    """
    Voisinage Insertion :
    Retire le job à la position i et l'insère à la position j (i != j).
    Note : On évite j == i + 1 car retirer en i et insérer en i+1 produit
    exactement le même mouvement que retirer en i+1 et insérer en i (déjà couvert).
    Taille du voisinage : (n - 1)^2
    """
    n = len(solution)
    moves = [(i, j) for i in range(n) for j in range(n) if i != j and j != i + 1]
    if shuffle:
        random.shuffle(moves)

    for i, j in moves:
        neighbor = solution[:]
        job = neighbor.pop(i)
        neighbor.insert(j, job)
        yield neighbor


def get_neighborhood_generator(name):
    """
    Fonction utilitaire (Factory) qui retourne la fonction de voisinage
    correspondant au nom passé en paramètre ('exchange', 'swap', 'insert').
    """
    neighborhoods = {
        "exchange": get_exchange_neighbors,
        "swap": get_swap_neighbors,
        "insert": get_insert_neighbors,
    }
    if name not in neighborhoods:
        raise ValueError(f"Voisinage inconnu '{name}'. Choix valides : {list(neighborhoods.keys())}")
    return neighborhoods[name]


# --- TEST UNITAIRE RAPIDE ---
if __name__ == "__main__":
    test_sol = [0, 1, 2, 3]
    print(f"Solution de base : {test_sol}\n")

    for name in ["exchange", "swap", "insert"]:
        gen = get_neighborhood_generator(name)
        voisins = list(gen(test_sol))
        print(f"Voisinage '{name}' ({len(voisins)} voisins) :")
        for v in voisins:
            print(f"  {v}")
        print()
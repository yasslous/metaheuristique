import sys
import os
import time
import random

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
tp2_dir = os.path.join(parent_dir, 'TP2')
if parent_dir not in sys.path:
    sys.path.append(parent_dir)
if tp2_dir not in sys.path:
    sys.path.append(tp2_dir)

from read_instances import load_wt100_instances
from objective_function import calculate_total_weighted_tardiness
from TP2.hill_climbing import get_initial_solution_from_tp1


class FastSMWTPEvaluator:
    """Évaluateur rapide avec cache de préfixes (Delta-Évaluation) pour SMTWTP."""
    def __init__(self, instance, sample_sol):
        self.instance = instance
        self.p, self.d, self.w = {}, {}, {}
        self.compatible = False

        jobs = instance.get("jobs", []) if isinstance(instance, dict) else []
        if not jobs or not sample_sol:
            return

        id_offset = min(sample_sol)
        for idx, job in enumerate(jobs):
            if isinstance(job, dict):
                jid = job.get("id", idx + id_offset)
                pj = job.get("p", job.get("processing_time"))
                dj = job.get("d", job.get("due_date"))
                wj = job.get("w", job.get("weight"))
            elif isinstance(job, (tuple, list)) and len(job) in (3, 4):
                if len(job) == 4:
                    jid, pj, dj, wj = job
                else:
                    jid = idx + id_offset
                    pj, dj, wj = job
            else:
                return
            if pj is None or dj is None or wj is None:
                return
            self.p[jid], self.d[jid], self.w[jid] = pj, dj, wj

        if all(jid in self.p for jid in sample_sol):
            ref_cost = calculate_total_weighted_tardiness(sample_sol, instance)
            self.compatible = True
            if self.full_eval(sample_sol) != ref_cost:
                self.compatible = False

    def full_eval(self, sol):
        if not self.compatible:
            return calculate_total_weighted_tardiness(sol, self.instance)
        t = total = 0
        p, d, w = self.p, self.d, self.w
        for jid in sol:
            t += p[jid]
            if t > d[jid]:
                total += w[jid] * (t - d[jid])
        return total

    def build_prefix_cache(self, sol):
        n = len(sol)
        C = [0] * n
        pref_cost = [0] * (n + 1)
        t = acc = 0
        p, d, w = self.p, self.d, self.w
        for idx, jid in enumerate(sol):
            t += p[jid]
            C[idx] = t
            if t > d[jid]:
                acc += w[jid] * (t - d[jid])
            pref_cost[idx + 1] = acc
        return C, pref_cost

    def eval_insert_delta(self, sol, i, j, C, pref_cost):
        if not self.compatible:
            cand = list(sol)
            job = cand.pop(i)
            cand.insert(j, job)
            return calculate_total_weighted_tardiness(cand, self.instance)

        n = len(sol)
        start = i if i < j else j
        t = C[start - 1] if start > 0 else 0
        acc = pref_cost[start]
        p, d, w = self.p, self.d, self.w
        moved_job = sol[i]

        if i < j:
            for k in range(i + 1, j + 1):
                jid = sol[k]
                t += p[jid]
                if t > d[jid]:
                    acc += w[jid] * (t - d[jid])
            t += p[moved_job]
            if t > d[moved_job]:
                acc += w[moved_job] * (t - d[moved_job])
            for k in range(j + 1, n):
                jid = sol[k]
                t += p[jid]
                if t > d[jid]:
                    acc += w[jid] * (t - d[jid])
        else:
            t += p[moved_job]
            if t > d[moved_job]:
                acc += w[moved_job] * (t - d[moved_job])
            for k in range(j, i):
                jid = sol[k]
                t += p[jid]
                if t > d[jid]:
                    acc += w[jid] * (t - d[jid])
            for k in range(i + 1, n):
                jid = sol[k]
                t += p[jid]
                if t > d[jid]:
                    acc += w[jid] * (t - d[jid])
        return acc


# --- OPÉRATEURS GÉNÉTIQUES (PERMUTATIONS) ---

def order_crossover_ox1(p1, p2):
    """Croisement OX1 : préserve un segment de p1 et complète dans l'ordre relatif de p2."""
    n = len(p1)
    a, b = sorted(random.sample(range(n), 2))
    child = [None] * n
    child[a:b + 1] = p1[a:b + 1]
    segment_set = set(child[a:b + 1])

    p2_filtered = [gene for gene in p2 if gene not in segment_set]
    idx = 0
    for i in range(n):
        if child[i] is None:
            child[i] = p2_filtered[idx]
            idx += 1
    return child


def position_based_crossover_pbx(p1, p2):
    """Croisement PBX : conserve un sous-ensemble aléatoire de positions fixes de p1."""
    n = len(p1)
    k = max(2, n // 3)
    fixed_positions = set(random.sample(range(n), k))
    child = [None] * n
    used = set()
    for pos in fixed_positions:
        child[pos] = p1[pos]
        used.add(p1[pos])

    p2_filtered = [gene for gene in p2 if gene not in used]
    idx = 0
    for i in range(n):
        if child[i] is None:
            child[i] = p2_filtered[idx]
            idx += 1
    return child


def mutate_insert(sol, mutation_rate=0.05):
    """
    Mutation génétique avec paramètre p = 0.05 (consigne de l'enseignante).
    Applique une insertion aléatoire si random() < mutation_rate.
    """
    s = list(sol)
    if random.random() < mutation_rate:
        n = len(s)
        i, j = random.sample(range(n), 2)
        job = s.pop(i)
        s.insert(j, job)
    return s


def fast_memetic_insert(sol, evaluator, samples=45):
    """Raffinement local rapide par échantillonnage Insert avec Delta-Évaluation."""
    curr = list(sol)
    n = len(curr)
    curr_cost = evaluator.full_eval(curr)
    C, pref_cost = evaluator.build_prefix_cache(curr) if evaluator.compatible else (None, None)

    best_i, best_j = -1, -1
    best_cost = curr_cost
    for _ in range(samples):
        i, j = random.sample(range(n), 2)
        c = evaluator.eval_insert_delta(curr, i, j, C, pref_cost)
        if c < best_cost:
            best_cost = c
            best_i, best_j = i, j

    if best_i != -1:
        job = curr.pop(best_i)
        curr.insert(best_j, job)
    return curr, best_cost


def shake_3way(sol):
    """Secousse circulaire de 3 tâches pour relancer la diversité."""
    s = list(sol)
    n = len(s)
    i, j, k = sorted(random.sample(range(n), 3))
    s[i], s[j], s[k] = s[j], s[k], s[i]
    return s


# --- AGENT DE REINFORCEMENT LEARNING (Q-LEARNING) ---

class QLearningOperatorSelector:
    """
    Agent Q-Learning pilotant le choix des opérateurs hybrides de l'AG :
    - 3 États : s0 (Diversité haute), s1 (Équilibre), s2 (Stagnation / Diversité basse)
    - 4 Actions :
        a0 : OX1 + Insert léger (30 essais)
        a1 : PBX + Insert léger (30 essais)
        a2 : OX1 + Intensification mémétique forte (90 essais Insert)
        a3 : OX1 + Secousse 3-way (diversification)
    """
    def __init__(self, n_states=3, n_actions=4, alpha=0.2, gamma=0.85, eps_start=0.30, eps_end=0.05):
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.eps = eps_start
        self.eps_end = eps_end
        self.q_table = [[0.0] * n_actions for _ in range(n_states)]
        self.action_counts = [0] * n_actions

    def get_state(self, population, stagnation_gens):
        """Détermine l'état discret à partir de la diversité génétique et de la stagnation."""
        if stagnation_gens >= 8:
            return 2  # État s2 : stagnation -> besoin d'intensification forte ou diversification

        # Mesure rapide de diversité sur un échantillon de paires
        n = len(population[0][0])
        sample_k = min(8, len(population))
        diffs = 0
        pairs = 0
        for i in range(sample_k):
            for j in range(i + 1, sample_k):
                diffs += sum(1 for a, b in zip(population[i][0], population[j][0]) if a != b)
                pairs += 1
        diversity_ratio = (diffs / (pairs * n)) if pairs > 0 else 0.5

        if diversity_ratio > 0.65:
            return 0  # État s0 : population très diverse (exploration)
        elif diversity_ratio > 0.30:
            return 1  # État s1 : recherche équilibrée
        return 2      # État s2 : population très homogène

    def select_action(self, state):
        if random.random() < self.eps:
            action = random.randrange(self.n_actions)
        else:
            max_q = max(self.q_table[state])
            best_actions = [a for a, q in enumerate(self.q_table[state]) if q == max_q]
            action = random.choice(best_actions)
        self.action_counts[action] += 1
        return action

    def update(self, state, action, reward, next_state, progress_ratio):
        best_next_q = max(self.q_table[next_state])
        td_target = reward + self.gamma * best_next_q
        self.q_table[state][action] += self.alpha * (td_target - self.q_table[state][action])
        # Décroissance progressive d'epsilon
        self.eps = max(self.eps_end, 0.30 * (1.0 - progress_ratio))


def tournament_select(population, k=3):
    candidates = random.sample(population, k)
    candidates.sort(key=lambda x: x[1])
    return candidates[0][0]


def genetic_algorithm_smtwtp(
    instance,
    pop_size=40,
    generations=75,
    mutation_rate=0.05,  # Paramètre p = 0.05 imposé par l'enseignante
    use_rl=True,
    seed=None,
):
    """
    Algorithme Génétique (AG) pour SMTWTP avec p_m = 0.05 :
    - Si use_rl=False : AG standard (OX1 + mutation p=0.05 + élitisme).
    - Si use_rl=True  : AG Mémétique piloté par Q-Learning (RL-HGA).
    """
    if seed is not None:
        random.seed(seed)

    start_time = time.perf_counter()

    wmdd_sol = get_initial_solution_from_tp1("wmdd", instance, seed=seed)
    evaluator = FastSMWTPEvaluator(instance, wmdd_sol)
    n = len(wmdd_sol)

    # 1. Initialisation de la population (20% autour de WMDD, 80% diversifiée)
    population = []
    wmdd_cost = evaluator.full_eval(wmdd_sol)
    population.append((list(wmdd_sol), wmdd_cost))

    n_wmdd_variants = max(1, pop_size // 5)
    for _ in range(n_wmdd_variants - 1):
        v = shake_3way(wmdd_sol)
        population.append((v, evaluator.full_eval(v)))

    while len(population) < pop_size:
        rnd_sol = list(wmdd_sol)
        random.shuffle(rnd_sol)
        population.append((rnd_sol, evaluator.full_eval(rnd_sol)))

    population.sort(key=lambda x: x[1])
    initial_cost = population[0][1]
    best_sol = list(population[0][0])
    best_cost = initial_cost

    rl_agent = QLearningOperatorSelector() if use_rl else None
    stagnation_gens = 0

    # 2. Boucle évolutionnaire
    for gen in range(1, generations + 1):
        new_pop = [
            (list(population[0][0]), population[0][1]),
            (list(population[1][0]), population[1][1]),
        ]

        if use_rl:
            state = rl_agent.get_state(population, stagnation_gens)
            action = rl_agent.select_action(state)
        else:
            state, action = 0, 0

        gen_reward = 0.0

        while len(new_pop) < pop_size:
            p1 = tournament_select(population, k=3)
            p2 = tournament_select(population, k=3)
            parent_best_cost = min(evaluator.full_eval(p1), evaluator.full_eval(p2))

            if not use_rl:
                # AG standard : croisement OX1 + mutation p = 0.05
                child = order_crossover_ox1(p1, p2)
                child = mutate_insert(child, mutation_rate=mutation_rate)
                child_cost = evaluator.full_eval(child)
            else:
                # AG Hybride piloté par RL selon l'action choisie
                if action == 0:
                    child = order_crossover_ox1(p1, p2)
                    child = mutate_insert(child, mutation_rate=mutation_rate)
                    child, child_cost = fast_memetic_insert(child, evaluator, samples=25)
                elif action == 1:
                    child = position_based_crossover_pbx(p1, p2)
                    child = mutate_insert(child, mutation_rate=mutation_rate)
                    child, child_cost = fast_memetic_insert(child, evaluator, samples=25)
                elif action == 2:
                    child = order_crossover_ox1(p1, p2)
                    child = mutate_insert(child, mutation_rate=mutation_rate)
                    child, child_cost = fast_memetic_insert(child, evaluator, samples=80)
                else:
                    child = order_crossover_ox1(p1, p2)
                    child = shake_3way(child)
                    child = mutate_insert(child, mutation_rate=mutation_rate)
                    child_cost = evaluator.full_eval(child)

            new_pop.append((child, child_cost))

            # Calcul de la récompense RL
            if use_rl:
                if child_cost < parent_best_cost:
                    gen_reward += 100.0 * (parent_best_cost - child_cost) / (parent_best_cost + 1.0)
                if child_cost < best_cost:
                    gen_reward += 15.0

        new_pop.sort(key=lambda x: x[1])
        population = new_pop[:pop_size]

        if population[0][1] < best_cost:
            best_cost = population[0][1]
            best_sol = list(population[0][0])
            stagnation_gens = 0
        else:
            stagnation_gens += 1

        if use_rl:
            next_state = rl_agent.get_state(population, stagnation_gens)
            avg_reward = gen_reward / max(1, pop_size - 2)
            rl_agent.update(state, action, avg_reward, next_state, gen / generations)

    return {
        "solution": best_sol,
        "initial_cost": initial_cost,
        "final_cost": best_cost,
        "time": time.perf_counter() - start_time,
        "rl_actions": rl_agent.action_counts if use_rl else None,
    }


# --- TEST RAPIDE SUR INSTANCE #1 ---
if __name__ == "__main__":
    txt_path = os.path.join(parent_dir, "wt100.txt")
    instances = load_wt100_instances(txt_path)
    inst = instances[0]

    print(f"=== Test Bonus (AG vs AG + Q-Learning, p=0.05) sur Instance #{inst['id']} ===", flush=True)
    r_ga = genetic_algorithm_smtwtp(inst, mutation_rate=0.05, use_rl=False, seed=42)
    print(f"1. AG Standard (p=0.05)          | Init: {r_ga['initial_cost']} -> Final: {r_ga['final_cost']} | Temps: {r_ga['time']:.3f}s", flush=True)

    r_rl = genetic_algorithm_smtwtp(inst, mutation_rate=0.05, use_rl=True, seed=42)
    print(f"2. AG Hybride + Q-Learning (p=0.05)| Init: {r_rl['initial_cost']} -> Final: {r_rl['final_cost']} | Temps: {r_rl['time']:.3f}s", flush=True)
    print(f"   Répartition des actions choisies par l'agent RL [a0, a1, a2, a3] : {r_rl['rl_actions']}", flush=True)
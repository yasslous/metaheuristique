import sys
import os
import time
import random
import inspect

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
tp2_dir = os.path.join(parent_dir, 'TP2')
tp3_dir = os.path.dirname(os.path.abspath(__file__))

for path in (parent_dir, tp2_dir, tp3_dir):
    if path not in sys.path:
        sys.path.append(path)

from read_instances import load_wt100_instances
from objective_function import calculate_total_weighted_tardiness
from TP2.hill_climbing import get_initial_solution_from_tp1
from TP2.vnd import vnd
from path_relinking import relink_elite_pool


class FastSMWTPEvaluator:
    """
    Évaluateur rapide avec Delta-Évaluation : réutilise le début inchangé
    de la séquence pour accélérer les évaluations dans la boucle Tabou.
    """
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

    def eval_swap_delta(self, sol, i, j, C, pref_cost):
        if not self.compatible:
            cand = list(sol)
            cand[i], cand[j] = cand[j], cand[i]
            return calculate_total_weighted_tardiness(cand, self.instance)

        if i > j:
            i, j = j, i
        n = len(sol)
        t = C[i - 1] if i > 0 else 0
        acc = pref_cost[i]
        p, d, w = self.p, self.d, self.w

        for k in range(i, j + 1):
            jid = sol[j] if k == i else (sol[i] if k == j else sol[k])
            t += p[jid]
            if t > d[jid]:
                acc += w[jid] * (t - d[jid])
        acc += pref_cost[n] - pref_cost[j + 1]
        return acc


def shake_3way(solution):
    """Perturbation de 3 tâches (Beausoleil, Sec. 3.5) en cas de stagnation."""
    s = list(solution)
    n = len(s)
    if n < 3:
        return s
    i, j, k = sorted(random.sample(range(n), 3))
    if random.random() < 0.5:
        s[i], s[j], s[k] = s[j], s[k], s[i]
    else:
        s[i], s[j], s[k] = s[k], s[i], s[j]
    return s


def update_elite_pool(elite_pool, candidate_sol, candidate_cost, max_size=3):
    """Conserve les 3 meilleures solutions distinctes."""
    for sol, cost in elite_pool:
        if cost == candidate_cost and sol == candidate_sol:
            return
    elite_pool.append((list(candidate_sol), candidate_cost))
    elite_pool.sort(key=lambda x: x[1])
    if len(elite_pool) > max_size:
        elite_pool.pop()


def tabu_search(
    instance,
    init="wmdd",
    neighborhood="insert",
    max_iter=150,
    candidate_size=100,
    tenure_range=(5, 15),
    use_frequency=True,
    use_large_step=True,
    stagnation_limit=25,
    polish_with_vnd=True,
    use_path_relinking=True,
    seed=None,
):
    if seed is not None:
        random.seed(seed)

    start_time = time.perf_counter()

    # 1. Solution initiale (WMDD du TP1 ou EDD de l'article)
    base_sol = get_initial_solution_from_tp1("wmdd", instance, seed=seed)
    evaluator = FastSMWTPEvaluator(instance, base_sol)

    if init == "edd" and evaluator.compatible:
        curr_sol = sorted(base_sol, key=lambda jid: evaluator.d[jid])
    else:
        curr_sol = base_sol if init == "wmdd" else get_initial_solution_from_tp1(init, instance, seed=seed)

    curr_cost = evaluator.full_eval(curr_sol)
    initial_cost = curr_cost

    n = len(curr_sol)
    max_jid = max(curr_sol)
    best_sol = list(curr_sol)
    best_cost = curr_cost
    elite_pool = [(list(best_sol), best_cost)]

    # Mémoires : Liste Tabou + Fréquence de déplacement
    tabu_until = [0] * (max_jid + 1)
    transition_freq = [0] * (max_jid + 1)
    non_improve_count = 0

    # 2. Boucle principale Tabou
    for it in range(1, max_iter + 1):
        C, pref_cost = evaluator.build_prefix_cache(curr_sol) if evaluator.compatible else (None, None)

        best_move = None
        best_cand_real_cost = float("inf")
        best_cand_eval_score = float("inf")
        best_moved_jobs = ()

        for _ in range(candidate_size):
            i, j = random.sample(range(n), 2)
            if neighborhood == "swap":
                moved_jobs = (curr_sol[i], curr_sol[j])
                real_cost = evaluator.eval_swap_delta(curr_sol, i, j, C, pref_cost)
                move_op = ("swap", i, j)
            else:
                moved_jobs = (curr_sol[i],)
                real_cost = evaluator.eval_insert_delta(curr_sol, i, j, C, pref_cost)
                move_op = ("insert", i, j)

            # Tabou + Critère d'aspiration global
            is_tabu = any(tabu_until[jb] > it for jb in moved_jobs)
            if is_tabu and not (real_cost < best_cost):
                continue

            # Pénalisation par fréquence si le mouvement n'améliore pas le coût courant
            eval_score = float(real_cost)
            if use_frequency and real_cost >= curr_cost:
                freq_pen = sum(transition_freq[jb] for jb in moved_jobs) / (it + 1)
                eval_score += 0.15 * freq_pen * (curr_cost / max(1, n))

            if eval_score < best_cand_eval_score:
                best_cand_eval_score = eval_score
                best_cand_real_cost = real_cost
                best_move = move_op
                best_moved_jobs = moved_jobs

        if best_move is None:
            i, j = random.sample(range(n), 2)
            best_move = (neighborhood, i, j)
            best_moved_jobs = (curr_sol[i],) if neighborhood == "insert" else (curr_sol[i], curr_sol[j])
            best_cand_real_cost = (
                evaluator.eval_insert_delta(curr_sol, i, j, C, pref_cost)
                if neighborhood == "insert"
                else evaluator.eval_swap_delta(curr_sol, i, j, C, pref_cost)
            )

        op_type, i, j = best_move
        if op_type == "swap":
            curr_sol[i], curr_sol[j] = curr_sol[j], curr_sol[i]
        else:
            job = curr_sol.pop(i)
            curr_sol.insert(j, job)
        curr_cost = best_cand_real_cost

        tenure = random.randint(tenure_range[0], tenure_range[1])
        for jb in best_moved_jobs:
            tabu_until[jb] = it + tenure
            transition_freq[jb] += 1

        if curr_cost < best_cost:
            best_cost = curr_cost
            best_sol = list(curr_sol)
            non_improve_count = 0
            update_elite_pool(elite_pool, best_sol, best_cost, max_size=3)
        else:
            non_improve_count += 1

        if use_large_step and non_improve_count >= stagnation_limit:
            curr_sol = shake_3way(best_sol)
            curr_cost = evaluator.full_eval(curr_sol)
            non_improve_count = 0

    # 3. Polissage VND des solutions élite (si initial_sol est supporté dans vnd.py)
    if polish_with_vnd and "initial_sol" in inspect.signature(vnd).parameters:
        polished_pool = []
        for sol, _ in elite_pool:
            v_res = vnd(instance, order=["exchange", "swap", "insert"], strategy="fixed", select="first", initial_sol=sol)
            update_elite_pool(polished_pool, v_res["solution"], v_res["final_cost"], max_size=3)
        elite_pool = polished_pool
        if elite_pool[0][1] < best_cost:
            best_sol, best_cost = elite_pool[0]

    # 4. Path Relinking final sur l'ensemble élite
    if use_path_relinking and len(elite_pool) >= 2:
        pr_sol, pr_cost = relink_elite_pool(elite_pool, instance, eval_fn=evaluator.full_eval)
        if pr_cost < best_cost:
            best_sol = pr_sol
            best_cost = pr_cost

    return {
        "solution": best_sol,
        "initial_cost": initial_cost,
        "final_cost": best_cost,
        "time": time.perf_counter() - start_time,
    }


def beausoleil_baseline_ts(instance, seed=None):
    """Version fidèle à l'article : EDD + Swap + Tenure fixe=3 + Path Relinking."""
    return tabu_search(
        instance, init="edd", neighborhood="swap", tenure_range=(3, 3),
        polish_with_vnd=False, use_path_relinking=True, seed=seed
    )


def adapted_tabu_search(instance, seed=None):
    """Notre version adaptée TP3 : WMDD + Insert + Tenure [5,15] + VND + Path Relinking."""
    return tabu_search(
        instance, init="wmdd", neighborhood="insert", tenure_range=(5, 15),
        polish_with_vnd=True, use_path_relinking=True, seed=seed
    )


# --- TEST RAPIDE IMMÉDIAT ---
if __name__ == "__main__":
    txt_path = os.path.join(parent_dir, "wt100.txt")
    instances = load_wt100_instances(txt_path)
    inst = instances[0]

    print(f"=== Test rapide TP3 sur Instance #{inst['id']} ===", flush=True)
    r_art = beausoleil_baseline_ts(inst, seed=42)
    print(f"1. Article Beausoleil (EDD + Swap)   | Init: {r_art['initial_cost']} -> Final: {r_art['final_cost']} | Temps: {r_art['time']:.3f}s", flush=True)

    r_adp = adapted_tabu_search(inst, seed=42)
    print(f"2. Notre TS Adaptée (WMDD + Insert)  | Init: {r_adp['initial_cost']} -> Final: {r_adp['final_cost']} | Temps: {r_adp['time']:.3f}s", flush=True)
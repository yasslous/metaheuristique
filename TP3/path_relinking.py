import sys
import os
import random

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from objective_function import calculate_total_weighted_tardiness


def path_relinking(init_sol, guide_sol, instance, eval_fn=None, max_candidates=25):
    """
    Relie `init_sol` vers `guide_sol` pas à pas en alternant Insert et Exchange
    pour explorer les solutions intermédiaires.
    """
    if eval_fn is None:
        eval_fn = lambda s: calculate_total_weighted_tardiness(s, instance)

    curr = list(init_sol)
    guide = list(guide_sol)
    n = len(curr)

    best_sol = list(curr)
    best_cost = eval_fn(best_sol)

    step = 0
    while curr != guide and step < n:
        mismatches = [p for p in range(n) if curr[p] != guide[p]]
        if not mismatches:
            break

        if len(mismatches) > max_candidates:
            mismatches = random.sample(mismatches, max_candidates)

        best_step_sol = None
        best_step_cost = float("inf")
        use_insert = (step % 2 == 0)

        for p in mismatches:
            q = curr.index(guide[p])
            if q == p:
                continue

            cand = list(curr)
            if use_insert:
                job = cand.pop(q)
                cand.insert(p, job)
            else:
                cand[p], cand[q] = cand[q], cand[p]

            cost = eval_fn(cand)
            if cost < best_step_cost:
                best_step_cost = cost
                best_step_sol = cand

        if best_step_sol is None or best_step_sol == curr:
            break

        curr = best_step_sol
        step += 1

        if best_step_cost < best_cost and curr != init_sol and curr != guide_sol:
            best_cost = best_step_cost
            best_sol = list(curr)

    return best_sol, best_cost


def relink_elite_pool(elite_pool, instance, eval_fn=None):
    """
    Applique le Path Relinking sur toutes les paires de l'ensemble élite (top 3).
    """
    if len(elite_pool) < 2:
        return elite_pool[0] if elite_pool else (None, float("inf"))

    sorted_elite = sorted(elite_pool, key=lambda x: x[1])
    best_sol = list(sorted_elite[0][0])
    best_cost = sorted_elite[0][1]

    for i in range(len(sorted_elite)):
        for j in range(i + 1, len(sorted_elite)):
            guide_sol, _ = sorted_elite[i]
            init_sol, _ = sorted_elite[j]
            pr_sol, pr_cost = path_relinking(init_sol, guide_sol, instance, eval_fn=eval_fn)
            if pr_cost < best_cost:
                best_cost = pr_cost
                best_sol = pr_sol

    return best_sol, best_cost
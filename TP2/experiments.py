import sys
import os
import csv
import time
import statistics
from concurrent.futures import ProcessPoolExecutor, as_completed

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
tp2_dir = os.path.dirname(os.path.abspath(__file__))

for path in (parent_dir, tp2_dir):
    if path not in sys.path:
        sys.path.append(path)

from read_instances import load_wt100_instances
from hill_climbing import hill_climbing


def load_bks(bks_path):
    if os.path.exists(bks_path):
        with open(bks_path, 'r') as f:
            return [int(x) for x in f.read().split()]
    return None


def compute_deviation(cost, best_known):
    if best_known == 0:
        return 0.0 if cost == 0 else float('inf')
    return 100.0 * (cost - best_known) / best_known


def process_single_instance(args):
    """
    Fonction exécutée en parallèle sur un cœur CPU pour une instance donnée.
    """
    idx, inst, num_runs, bks_value = args
    inst_id = inst["id"]

    selections = ["first", "best"]
    neighborhoods = ["exchange", "swap", "insert"]
    inits = ["rnd", "edd", "wmdd"]

    instance_runs = []

    for sel in selections:
        for vois in neighborhoods:
            for ini in inits:
                config_name = f"{sel}_{vois}_{ini}"

                # Optimisation : 'best' + heuristique déterministe ('edd' ou 'wmdd')
                # donne toujours le même résultat -> 1 seul calcul au lieu de 30 !
                is_deterministic = (sel == "best" and ini in ("edd", "wmdd"))

                if is_deterministic:
                    res = hill_climbing(inst, select=sel, voisinage=vois, init=ini, seed=1)
                    for run_id in range(1, num_runs + 1):
                        instance_runs.append({
                            "instance_id": inst_id,
                            "config": config_name,
                            "select": sel,
                            "voisinage": vois,
                            "init": ini,
                            "run": run_id,
                            "initial_cost": res["initial_cost"],
                            "final_cost": res["final_cost"],
                            "time": res["time"],
                            "iterations": res["iterations"]
                        })
                else:
                    for run_id in range(1, num_runs + 1):
                        seed = 1000 * inst_id + run_id
                        res = hill_climbing(inst, select=sel, voisinage=vois, init=ini, seed=seed)
                        instance_runs.append({
                            "instance_id": inst_id,
                            "config": config_name,
                            "select": sel,
                            "voisinage": vois,
                            "init": ini,
                            "run": run_id,
                            "initial_cost": res["initial_cost"],
                            "final_cost": res["final_cost"],
                            "time": res["time"],
                            "iterations": res["iterations"]
                        })

    # Référence BKS
    bks = bks_value if bks_value is not None else min(r["final_cost"] for r in instance_runs)

    detailed_rows = []
    summary_rows = []

    for sel in selections:
        for vois in neighborhoods:
            for ini in inits:
                config_name = f"{sel}_{vois}_{ini}"
                subset = [r for r in instance_runs if r["config"] == config_name]

                devs, times, costs = [], [], []
                for r in subset:
                    dev = compute_deviation(r["final_cost"], bks)
                    r["bks"] = bks
                    r["deviation_pct"] = round(dev, 4)
                    detailed_rows.append(r)

                    devs.append(dev)
                    times.append(r["time"])
                    costs.append(r["final_cost"])

                summary_rows.append({
                    "instance_id": inst_id,
                    "config": config_name,
                    "select": sel,
                    "voisinage": vois,
                    "init": ini,
                    "bks_used": bks,
                    "avg_cost": round(statistics.mean(costs), 2),
                    "best_cost": min(costs),
                    "avg_deviation_pct": round(statistics.mean(devs), 4),
                    "avg_time_sec": round(statistics.mean(times), 6)
                })

    return inst_id, detailed_rows, summary_rows


def run_parallel_experiments(instances, num_runs=30, instance_indices=None, bks_list=None):
    if instance_indices is None:
        instance_indices = list(range(len(instances)))

    results_dir = os.path.join(parent_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    detailed_csv_path = os.path.join(results_dir, "hc_detailed_runs.csv")
    summary_csv_path = os.path.join(results_dir, "hc_summary_by_instance.csv")

    tasks = []
    for idx in instance_indices:
        bks_val = bks_list[idx] if (bks_list is not None and idx < len(bks_list)) else None
        tasks.append((idx, instances[idx], num_runs, bks_val))

    all_detailed_rows = []
    all_summary_rows = []

    total_tasks = len(tasks)
    start_global = time.perf_counter()
    print(f"🚀 Lancement en parallèle sur {os.cpu_count()} cœurs CPU ({total_tasks} instances)...")

    # Exécution parallèle multi-cœurs
    with ProcessPoolExecutor() as executor:
        futures = {executor.submit(process_single_instance, t): t[0] for t in tasks}
        completed = 0

        for future in as_completed(futures):
            inst_id, det_rows, sum_rows = future.result()
            all_detailed_rows.extend(det_rows)
            all_summary_rows.extend(sum_rows)
            completed += 1
            elapsed = time.perf_counter() - start_global
            print(f"  [{completed}/{total_tasks}] Instance #{inst_id} terminée (temps écoulé : {elapsed:.1f}s)")

    # Tri propre par instance_id avant sauvegarde
    all_detailed_rows.sort(key=lambda x: (x["instance_id"], x["config"], x["run"]))
    all_summary_rows.sort(key=lambda x: (x["instance_id"], x["config"]))

    if all_detailed_rows:
        with open(detailed_csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=all_detailed_rows[0].keys())
            writer.writeheader()
            writer.writerows(all_detailed_rows)

    if all_summary_rows:
        with open(summary_csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=all_summary_rows[0].keys())
            writer.writeheader()
            writer.writerows(all_summary_rows)

    print(f"\n✅ Terminé en {time.perf_counter() - start_global:.1f}s !")
    print(f"📄 Détails : {detailed_csv_path}")
    print(f"📊 Résumé  : {summary_csv_path}")

    return all_summary_rows


if __name__ == "__main__":
    txt_path = os.path.join(parent_dir, "wt100.txt")
    bks_path = os.path.join(parent_dir, "wtopt100.txt")

    instances = load_wt100_instances(txt_path)
    bks_list = load_bks(bks_path)

    # Choisissez l'échantillon voulu :
    # - list(range(10))  -> 10 premières instances (~15-30 secondes)
    # - list(range(25))  -> 25 instances (~1 minute)
    # - None             -> Les 100 instances complètes
    selected_indices = None

    summary = run_parallel_experiments(
        instances=instances,
        num_runs=30,
        instance_indices=selected_indices,
        bks_list=bks_list
    )

    print("\n=== CLASSEMENT MOYEN DES 18 VERSIONS ===")
    print(f"{'Configuration':<22} | {'Déviation Moy (%)':>18} | {'Temps Moy (s)':>15}")
    print("-" * 62)

    configs = sorted(list(set(row["config"] for row in summary)))
    ranked = []
    for cfg in configs:
        rows = [r for r in summary if r["config"] == cfg]
        mean_dev = statistics.mean(r["avg_deviation_pct"] for r in rows)
        mean_time = statistics.mean(r["avg_time_sec"] for r in rows)
        ranked.append((mean_dev, mean_time, cfg))

    for mean_dev, mean_time, cfg in sorted(ranked):
        print(f"{cfg:<22} | {mean_dev:>17.4f}% | {mean_time:>14.6f}s")
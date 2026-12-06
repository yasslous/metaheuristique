import sys
import os
import csv
import time
import math
import random
import statistics
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
tp2_dir = os.path.join(parent_dir, 'TP2')
tp3_dir = os.path.join(parent_dir, 'TP3')
tp4_dir = os.path.dirname(os.path.abspath(__file__))

for path in (parent_dir, tp2_dir, tp3_dir, tp4_dir):
    if path not in sys.path:
        sys.path.append(path)

from read_instances import load_wt100_instances
from gvns import gvns
from tabu_search import adapted_tabu_search
from rl_genetic_algorithm import genetic_algorithm_smtwtp


def load_bks(bks_path):
    if os.path.exists(bks_path):
        with open(bks_path, 'r') as f:
            return [int(x) for x in f.read().split()]
    return None


def compute_deviation(cost, best_known):
    if best_known == 0:
        return 0.0 if cost == 0 else None
    return 100.0 * (cost - best_known) / best_known


METHODS = [
    {"name": "1_TP2_GVNS_wmdd",            "group": "TP2_TP3"},
    {"name": "2_TP3_Tabu_PR_Adapted",      "group": "TP2_TP3"},
    {"name": "3_Bonus_GA_Standard (p=0.05)", "group": "GA_Base"},
    {"name": "4_Bonus_GA_RL_QLearning (p=0.05)", "group": "GA_RL"},
]


def run_method(m_name, inst, seed):
    if m_name == "1_TP2_GVNS_wmdd":
        return gvns(inst, init="wmdd", k_max=4, max_iter=12, vnd_strategy="fixed", vnd_select="first", seed=seed)
    elif m_name == "2_TP3_Tabu_PR_Adapted":
        return adapted_tabu_search(inst, seed=seed)
    elif m_name == "3_Bonus_GA_Standard (p=0.05)":
        return genetic_algorithm_smtwtp(inst, pop_size=40, generations=75, mutation_rate=0.05, use_rl=False, seed=seed)
    elif m_name == "4_Bonus_GA_RL_QLearning (p=0.05)":
        return genetic_algorithm_smtwtp(inst, pop_size=40, generations=75, mutation_rate=0.05, use_rl=True, seed=seed)
    raise ValueError(m_name)


def evaluate_instance(args):
    idx, inst, num_runs, bks_val = args
    inst_id = inst["id"]
    raw_results = {}

    for m in METHODS:
        m_name = m["name"]
        runs = [run_method(m_name, inst, seed=1000 * inst_id + r) for r in range(1, num_runs + 1)]
        raw_results[m_name] = runs

    bks = bks_val if bks_val is not None else min(
        r["final_cost"] for runs in raw_results.values() for r in runs
    )

    summary_rows = []
    for m in METHODS:
        m_name = m["name"]
        runs = raw_results[m_name]
        costs = [r["final_cost"] for r in runs]
        times = [r["time"] for r in runs]
        valid_devs = [d for d in (compute_deviation(c, bks) for c in costs) if d is not None]

        summary_rows.append({
            "instance_id": inst_id,
            "method": m_name,
            "group": m["group"],
            "f_min": min(costs),
            "f_med": round(statistics.median(costs), 2),
            "f_max": max(costs),
            "avg_deviation_pct": round(statistics.mean(valid_devs), 4) if valid_devs else None,
            "avg_time_sec": round(statistics.mean(times), 6),
        })

    return inst_id, summary_rows


def generate_bonus_chart(global_stats, output_path):
    global_stats.sort(key=lambda x: x["mean_dev"], reverse=True)
    palette = {"TP2_TP3": "#2b8cbe", "GA_Base": "#d95f02", "GA_RL": "#1b9e77"}

    names = [x["method"] for x in global_stats]
    devs = [x["mean_dev"] for x in global_stats]
    times = [x["mean_time"] for x in global_stats]
    colors = [palette[x["group"]] for x in global_stats]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
    fig.suptitle("Bonus Innovation : Algorithme Génétique Hybride + Q-Learning (p=0.05) vs TP2 & TP3", fontsize=13, fontweight="bold")

    max_dev = max((d for d in devs if math.isfinite(d)), default=1.0) or 1.0
    bars1 = ax1.barh(names, devs, color=colors, edgecolor="black", alpha=0.9)
    ax1.set_xlabel("Déviation moyenne par rapport au BKS (%) — plus bas = meilleur")
    ax1.set_title("Qualité des solutions (Déviation %)")
    ax1.grid(axis="x", linestyle="--", alpha=0.5)
    for bar in bars1:
        w = bar.get_width()
        ax1.text(w + max_dev * 0.015, bar.get_y() + bar.get_height() / 2, f"{w:.2f}%", va="center", fontsize=9)
    ax1.set_xlim(0, max_dev * 1.22)

    max_time = max((t for t in times if math.isfinite(t)), default=1.0) or 1.0
    bars2 = ax2.barh(names, times, color=colors, edgecolor="black", alpha=0.9)
    ax2.set_xlabel("Temps moyen par run (secondes)")
    ax2.set_title("Temps de calcul CPU")
    ax2.grid(axis="x", linestyle="--", alpha=0.5)
    for bar in bars2:
        w = bar.get_width()
        ax2.text(w + max_time * 0.015, bar.get_y() + bar.get_height() / 2, f"{w:.4f}s", va="center", fontsize=9)
    ax2.set_xlim(0, max_time * 1.24)

    legend_elements = [
        Patch(facecolor="#2b8cbe", edgecolor="black", label="Métaheuristiques TP2 & TP3 (GVNS / Tabu+PR)"),
        Patch(facecolor="#d95f02", edgecolor="black", label="AG Standard (p = 0.05, sans RL)"),
        Patch(facecolor="#1b9e77", edgecolor="black", label="AG Hybride + Q-Learning (p = 0.05, Innovation)"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=3, fontsize=9.5, frameon=True)

    plt.tight_layout(rect=[0, 0.09, 1, 0.92])
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"📊 Graphique Bonus sauvegardé dans : {output_path}", flush=True)


if __name__ == "__main__":
    txt_path = os.path.join(parent_dir, "wt100.txt")
    bks_path = os.path.join(parent_dir, "wtopt100.txt")

    instances = load_wt100_instances(txt_path)
    bks_list = load_bks(bks_path)

    random.seed(42)
    sample_indices = sorted(random.sample(range(len(instances)), 15))
    num_runs = 11

    print(f"🚀 Lancement Benchmark Bonus (p=0.05) sur {os.cpu_count()} cœurs (15 instances, k={num_runs})...", flush=True)
    tasks = [(idx, instances[idx], num_runs, bks_list[idx] if (bks_list and idx < len(bks_list)) else None) for idx in sample_indices]

    all_rows = []
    t0 = time.perf_counter()

    with ProcessPoolExecutor() as executor:
        futures = [executor.submit(evaluate_instance, t) for t in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            inst_id, rows = future.result()
            all_rows.extend(rows)
            print(f"  [{i}/15] Instance #{inst_id} terminée ({time.perf_counter() - t0:.1f}s)", flush=True)

    results_dir = os.path.join(parent_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    csv_path = os.path.join(results_dir, "tp4_bonus_rl_ga_comparison.csv")
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)

    global_stats = []
    for m in METHODS:
        m_name = m["name"]
        subset = [r for r in all_rows if r["method"] == m_name]
        valid_devs = [r["avg_deviation_pct"] for r in subset if r["avg_deviation_pct"] is not None]
        global_stats.append({
            "method": m_name,
            "group": m["group"],
            "mean_dev": statistics.mean(valid_devs) if valid_devs else 0.0,
            "mean_time": statistics.mean(r["avg_time_sec"] for r in subset),
        })

    print("\n=== BILAN GLOBAL : TP2 vs TP3 vs AG STANDARD vs AG HYBRIDE + Q-LEARNING (p=0.05) ===", flush=True)
    print(f"{'Méthode':<38} | {'Déviation Moy (%)':>18} | {'Temps Moy (s)':>15}", flush=True)
    print("-" * 77, flush=True)
    for row in sorted(global_stats, key=lambda x: x["mean_dev"]):
        print(f"{row['method']:<38} | {row['mean_dev']:>17.4f}% | {row['mean_time']:>14.6f}s", flush=True)

    chart_path = os.path.join(results_dir, "tp4_bonus_rl_ga_comparison.png")
    generate_bonus_chart(global_stats, chart_path)
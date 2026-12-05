import sys
import os
import csv
import time
import math
import random
import argparse
import statistics
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
tp2_dir = os.path.dirname(os.path.abspath(__file__))

for path in (parent_dir, tp2_dir):
    if path not in sys.path:
        sys.path.append(path)

from read_instances import load_wt100_instances
from hill_climbing import hill_climbing
from vnd import vnd


def load_bks(bks_path):
    if os.path.exists(bks_path):
        with open(bks_path, 'r') as f:
            return [int(x) for x in f.read().split()]
    return None


def compute_deviation(cost, best_known):
    """
    Calcule la déviation relative en %.
    Retourne None si best_known == 0 et cost > 0 pour éviter une division par zéro (Inf).
    """
    if best_known == 0:
        return 0.0 if cost == 0 else None
    return 100.0 * (cost - best_known) / best_known


# Définition des méthodes comparées (Hill Climbing vs VND)
METHODS = [
    # --- Descentes simples (Hill Climbing) ---
    {"name": "HC_first_exch_rnd",   "family": "HC",  "fn": "hc",  "params": {"select": "first", "voisinage": "exchange", "init": "rnd"},  "det": False},
    {"name": "HC_first_swap_rnd",   "family": "HC",  "fn": "hc",  "params": {"select": "first", "voisinage": "swap",     "init": "rnd"},  "det": False},
    {"name": "HC_first_ins_rnd",    "family": "HC",  "fn": "hc",  "params": {"select": "first", "voisinage": "insert",   "init": "rnd"},  "det": False},
    {"name": "HC_first_ins_wmdd",   "family": "HC",  "fn": "hc",  "params": {"select": "first", "voisinage": "insert",   "init": "wmdd"}, "det": False},
    {"name": "HC_best_ins_wmdd",    "family": "HC",  "fn": "hc",  "params": {"select": "best",  "voisinage": "insert",   "init": "wmdd"}, "det": True},

    # --- Variantes VND ---
    {"name": "VND_exch-swap-ins_rnd",       "family": "VND", "fn": "vnd", "params": {"order": ["exchange", "swap", "insert"], "strategy": "fixed",  "select": "first", "init": "rnd"},  "det": False},
    {"name": "VND_exch-ins-swap_rnd",       "family": "VND", "fn": "vnd", "params": {"order": ["exchange", "insert", "swap"], "strategy": "fixed",  "select": "first", "init": "rnd"},  "det": False},
    {"name": "RVND_aleatoire_rnd",          "family": "VND", "fn": "vnd", "params": {"order": ["exchange", "swap", "insert"], "strategy": "random", "select": "first", "init": "rnd"},  "det": False},
    {"name": "VND_exch-swap-ins_wmdd",      "family": "VND", "fn": "vnd", "params": {"order": ["exchange", "swap", "insert"], "strategy": "fixed",  "select": "first", "init": "wmdd"}, "det": False},
    {"name": "VND_exch-ins-swap_wmdd",      "family": "VND", "fn": "vnd", "params": {"order": ["exchange", "insert", "swap"], "strategy": "fixed",  "select": "first", "init": "wmdd"}, "det": False},
    {"name": "RVND_aleatoire_wmdd",         "family": "VND", "fn": "vnd", "params": {"order": ["exchange", "swap", "insert"], "strategy": "random", "select": "first", "init": "wmdd"}, "det": False},
    {"name": "VND_maxIter5_wmdd",           "family": "VND", "fn": "vnd", "params": {"order": ["exchange", "swap", "insert"], "strategy": "fixed",  "select": "first", "init": "wmdd", "max_iter_per_nh": 5}, "det": False},
    {"name": "VND_best_exch-swap-ins_wmdd", "family": "VND", "fn": "vnd", "params": {"order": ["exchange", "swap", "insert"], "strategy": "fixed",  "select": "best",  "init": "wmdd"}, "det": True},
]


def evaluate_instance(args):
    idx, inst, num_runs, bks_val = args
    inst_id = inst["id"]
    raw_results = {}

    for m in METHODS:
        m_name = m["name"]
        runs_data = []

        if m["det"]:
            res = hill_climbing(inst, seed=1, **m["params"]) if m["fn"] == "hc" else vnd(inst, seed=1, **m["params"])
            runs_data = [res] * num_runs
        else:
            for r in range(1, num_runs + 1):
                seed = 1000 * inst_id + r
                res = hill_climbing(inst, seed=seed, **m["params"]) if m["fn"] == "hc" else vnd(inst, seed=seed, **m["params"])
                runs_data.append(res)

        raw_results[m_name] = runs_data

    if bks_val is not None:
        bks = bks_val
    else:
        bks = min(r["final_cost"] for runs in raw_results.values() for r in runs)

    summary_rows = []
    for m in METHODS:
        m_name = m["name"]
        runs_data = raw_results[m_name]
        raw_devs = [compute_deviation(r["final_cost"], bks) for r in runs_data]
        valid_devs = [d for d in raw_devs if d is not None]

        times = [r["time"] for r in runs_data]
        costs = [r["final_cost"] for r in runs_data]

        summary_rows.append({
            "instance_id": inst_id,
            "method": m_name,
            "family": m["family"],
            "avg_cost": round(statistics.mean(costs), 2),
            "avg_deviation_pct": round(statistics.mean(valid_devs), 4) if valid_devs else None,
            "avg_time_sec": round(statistics.mean(times), 6),
        })

    return inst_id, summary_rows


def load_existing_summary(csv_path):
    """
    Relit directement le fichier CSV déjà généré et nettoie les éventuelles valeurs 'inf'.
    """
    rows = []
    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_dev = row.get("avg_deviation_pct", "")
            dev_val = None
            if raw_dev not in ("", "None", None):
                try:
                    parsed = float(raw_dev)
                    if math.isfinite(parsed):
                        dev_val = parsed
                except ValueError:
                    dev_val = None

            rows.append({
                "instance_id": int(row["instance_id"]),
                "method": row["method"],
                "family": row["family"],
                "avg_cost": float(row["avg_cost"]),
                "avg_deviation_pct": dev_val,
                "avg_time_sec": float(row["avg_time_sec"]),
            })
    return rows


def generate_comparison_chart(global_stats, output_path):
    """
    Génère le graphique comparatif à 2 panneaux (Déviation moyenne % et Temps moyen s).
    """
    global_stats.sort(key=lambda x: x["mean_dev"], reverse=True)

    names = [x["method"] for x in global_stats]
    devs = [x["mean_dev"] for x in global_stats]
    times = [x["mean_time"] for x in global_stats]
    colors = ["#2b7bba" if x["family"] == "HC" else "#e66101" for x in global_stats]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7), sharey=True)
    fig.suptitle(
        "Comparaison Hill Climbing vs VND sur SMTWTP (15 instances aléatoires, k=30 runs)",
        fontsize=14,
        fontweight="bold",
    )

    # Panneau 1 : Déviation moyenne (%)
    max_dev = max((d for d in devs if math.isfinite(d)), default=1.0)
    max_dev = max_dev if max_dev > 0 else 1.0

    bars1 = ax1.barh(names, devs, color=colors, edgecolor="black", alpha=0.88)
    ax1.set_xlabel("Déviation moyenne par rapport au BKS (%) — plus bas = meilleur", fontsize=11)
    ax1.set_title("Qualité des solutions (Déviation %)", fontsize=12)
    ax1.grid(axis="x", linestyle="--", alpha=0.5)
    for bar in bars1:
        w = bar.get_width()
        ax1.text(w + max_dev * 0.015, bar.get_y() + bar.get_height() / 2, f"{w:.2f}%", va="center", fontsize=9)
    ax1.set_xlim(0, max_dev * 1.18)

    # Panneau 2 : Temps moyen (s)
    max_time = max((t for t in times if math.isfinite(t)), default=1.0)
    max_time = max_time if max_time > 0 else 1.0

    bars2 = ax2.barh(names, times, color=colors, edgecolor="black", alpha=0.88)
    ax2.set_xlabel("Temps de calcul moyen par run (secondes)", fontsize=11)
    ax2.set_title("Coût computationnel (Temps CPU)", fontsize=12)
    ax2.grid(axis="x", linestyle="--", alpha=0.5)
    for bar in bars2:
        w = bar.get_width()
        ax2.text(w + max_time * 0.015, bar.get_y() + bar.get_height() / 2, f"{w:.4f}s", va="center", fontsize=9)
    ax2.set_xlim(0, max_time * 1.22)

    legend_elements = [
        Patch(facecolor="#2b7bba", edgecolor="black", label="Hill Climbing (1 voisinage)"),
        Patch(facecolor="#e66101", edgecolor="black", label="VND (Multi-voisinages)"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=2, fontsize=11, frameon=True)

    plt.tight_layout(rect=[0, 0.06, 1, 0.94])
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"📊 Graphique sauvegardé dans : {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Comparaison Hill Climbing vs VND")
    parser.add_argument("--recompute", action="store_true", help="Forcer le recalcul complet des simulations")
    args = parser.parse_args()

    results_dir = os.path.join(parent_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, "hc_vs_vnd_summary.csv")

    # Si le CSV existe déjà et qu'on ne demande pas --recompute, on le réutilise directement !
    if os.path.exists(csv_path) and not args.recompute:
        print(f"⚡ Fichier existant détecté ({csv_path}) : chargement immédiat sans recalcul !")
        all_rows = load_existing_summary(csv_path)
    else:
        txt_path = os.path.join(parent_dir, "wt100.txt")
        bks_path = os.path.join(parent_dir, "wtopt100.txt")

        instances = load_wt100_instances(txt_path)
        bks_list = load_bks(bks_path)

        random.seed(42)
        sample_indices = sorted(random.sample(range(len(instances)), 15))
        print(f"🎲 15 instances sélectionnées aléatoirement (indices 0-based) : {sample_indices}")

        tasks = [
            (idx, instances[idx], 30, bks_list[idx] if (bks_list and idx < len(bks_list)) else None)
            for idx in sample_indices
        ]

        all_rows = []
        t0 = time.perf_counter()

        with ProcessPoolExecutor() as executor:
            futures = [executor.submit(evaluate_instance, t) for t in tasks]
            for i, future in enumerate(as_completed(futures), 1):
                inst_id, rows = future.result()
                all_rows.extend(rows)
                print(f"  [{i}/15] Instance #{inst_id} terminée ({time.perf_counter() - t0:.1f}s)")

        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
            writer.writeheader()
            writer.writerows(all_rows)

    # Agrégation globale sur les 15 instances
    global_stats = []
    for m in METHODS:
        m_name = m["name"]
        subset = [r for r in all_rows if r["method"] == m_name]
        valid_devs = [r["avg_deviation_pct"] for r in subset if r["avg_deviation_pct"] is not None]
        global_stats.append({
            "method": m_name,
            "family": m["family"],
            "mean_dev": statistics.mean(valid_devs) if valid_devs else 0.0,
            "mean_time": statistics.mean(r["avg_time_sec"] for r in subset),
        })

    print("\n=== TABLEAU COMPARATIF FINAL : HILL CLIMBING VS VND ===")
    print(f"{'Méthode':<30} | {'Famille':<7} | {'Déviation Moy (%)':>18} | {'Temps Moy (s)':>15}")
    print("-" * 78)
    for row in sorted(global_stats, key=lambda x: x["mean_dev"]):
        print(f"{row['method']:<30} | {row['family']:<7} | {row['mean_dev']:>17.4f}% | {row['mean_time']:>14.6f}s")

    chart_path = os.path.join(results_dir, "hc_vs_vnd_comparison.png")
    generate_comparison_chart(global_stats, chart_path)
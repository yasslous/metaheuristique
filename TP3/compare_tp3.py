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
tp3_dir = os.path.dirname(os.path.abspath(__file__))

for path in (parent_dir, tp3_dir):
    if path not in sys.path:
        sys.path.append(path)

from read_instances import load_wt100_instances
from tabu_search import tabu_search


def load_bks(bks_path):
    if os.path.exists(bks_path):
        with open(bks_path, 'r') as f:
            return [int(x) for x in f.read().split()]
    return None


def compute_deviation(cost, best_known):
    if best_known == 0:
        return 0.0 if cost == 0 else None
    return 100.0 * (cost - best_known) / best_known


def beausoleil_median_test(sample_adapted, sample_article):
    """Test statistique Chi2 de l'article (alpha=0.05, seuil=3.841)."""
    combined = sample_adapted + sample_article
    N = len(combined)
    med = statistics.median(combined)
    x_gt = sum(1 for v in sample_adapted if v > med)
    x_le = len(sample_adapted) - x_gt
    y_gt = sum(1 for v in sample_article if v > med)
    y_le = len(sample_article) - y_gt
    denom = (x_gt + y_gt) * (x_le + y_le) * (x_gt + x_le) * (y_gt + y_le)
    if denom == 0:
        return 0.0, False
    T = N * ((abs(x_gt * y_le - y_gt * x_le) - N) ** 2) / denom
    return round(T, 3), (T > 3.841 and statistics.median(sample_adapted) < statistics.median(sample_article))


METHODS = [
    {
        "name": "1_Article_Beausoleil (EDD+Swap+L=3)",
        "group": "Article",
        "params": dict(init="edd", neighborhood="swap", tenure_range=(3, 3), polish_with_vnd=False, use_path_relinking=True),
    },
    {
        "name": "2_Apport_WMDD (WMDD+Swap+L=3)",
        "group": "Step",
        "params": dict(init="wmdd", neighborhood="swap", tenure_range=(3, 3), polish_with_vnd=False, use_path_relinking=True),
    },
    {
        "name": "3_Apport_Insert (WMDD+Insert+L=3)",
        "group": "Step",
        "params": dict(init="wmdd", neighborhood="insert", tenure_range=(3, 3), polish_with_vnd=False, use_path_relinking=True),
    },
    {
        "name": "4_TP3_Complet (WMDD+Ins+L[5,15]+VND+PR)",
        "group": "Adapted",
        "params": dict(init="wmdd", neighborhood="insert", tenure_range=(5, 15), polish_with_vnd=True, use_path_relinking=True),
    },
]


def evaluate_instance(args):
    idx, inst, num_runs, bks_val = args
    inst_id = inst["id"]
    raw_results = {}

    for m in METHODS:
        runs_data = []
        for r in range(1, num_runs + 1):
            res = tabu_search(inst, seed=1000 * inst_id + r, **m["params"])
            runs_data.append(res)
        raw_results[m["name"]] = runs_data

    bks = bks_val if bks_val is not None else min(
        r["final_cost"] for runs in raw_results.values() for r in runs
    )

    art_costs = [r["final_cost"] for r in raw_results[METHODS[0]["name"]]]
    adp_costs = [r["final_cost"] for r in raw_results[METHODS[-1]["name"]]]
    chi2_T, h0_rejected = beausoleil_median_test(adp_costs, art_costs)

    summary_rows = []
    for m in METHODS:
        m_name = m["name"]
        runs_data = raw_results[m_name]
        costs = [r["final_cost"] for r in runs_data]
        times = [r["time"] for r in runs_data]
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
            "chi2_T": chi2_T if m == METHODS[-1] else "",
            "H0_rejected": h0_rejected if m == METHODS[-1] else "",
        })

    return inst_id, summary_rows, h0_rejected


def generate_chart(global_stats, output_path):
    global_stats.sort(key=lambda x: x["mean_dev"], reverse=True)
    palette = {"Article": "#d95f02", "Step": "#7570b3", "Adapted": "#1b9e77"}

    names = [x["method"] for x in global_stats]
    devs = [x["mean_dev"] for x in global_stats]
    times = [x["mean_time"] for x in global_stats]
    colors = [palette[x["group"]] for x in global_stats]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
    fig.suptitle("TP3 : Référence Article (Beausoleil) vs Notre Approche Adaptée (15 instances, k=11)", fontsize=13, fontweight="bold")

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
        Patch(facecolor="#d95f02", edgecolor="black", label="Référence Article (EDD + Swap + L=3)"),
        Patch(facecolor="#7570b3", edgecolor="black", label="Apports intermédiaires (+WMDD / +Insert)"),
        Patch(facecolor="#1b9e77", edgecolor="black", label="Notre TS Adaptée Complète (+Tenure [5,15] + VND + PR)"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=3, fontsize=9.5, frameon=True)

    plt.tight_layout(rect=[0, 0.09, 1, 0.92])
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"📊 Graphique sauvegardé dans : {output_path}", flush=True)


if __name__ == "__main__":
    txt_path = os.path.join(parent_dir, "wt100.txt")
    bks_path = os.path.join(parent_dir, "wtopt100.txt")

    instances = load_wt100_instances(txt_path)
    bks_list = load_bks(bks_path)

    random.seed(42)
    sample_indices = sorted(random.sample(range(len(instances)), 15))
    num_runs = 11

    print(f"🚀 Lancement parallèle TP3 sur {os.cpu_count()} cœurs (15 instances, k={num_runs} runs)...", flush=True)
    tasks = [(idx, instances[idx], num_runs, bks_list[idx] if (bks_list and idx < len(bks_list)) else None) for idx in sample_indices]

    all_rows = []
    rejected_count = 0
    t0 = time.perf_counter()

    with ProcessPoolExecutor() as executor:
        futures = [executor.submit(evaluate_instance, t) for t in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            inst_id, rows, h0_rej = future.result()
            all_rows.extend(rows)
            if h0_rej:
                rejected_count += 1
            print(f"  [{i}/15] Instance #{inst_id} terminée ({time.perf_counter() - t0:.1f}s)", flush=True)

    results_dir = os.path.join(parent_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    csv_path = os.path.join(results_dir, "tp3_beausoleil_vs_adapted.csv")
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

    print("\n=== COMPARAISON TP3 : ARTICLE DE BEAUSOLEIL vs NOTRE APPROCHE ADAPTÉE ===", flush=True)
    print(f"{'Méthode':<45} | {'Déviation Moy (%)':>18} | {'Temps Moy (s)':>15}", flush=True)
    print("-" * 84, flush=True)
    for row in sorted(global_stats, key=lambda x: x["mean_dev"]):
        print(f"{row['method']:<45} | {row['mean_dev']:>17.4f}% | {row['mean_time']:>14.6f}s", flush=True)

    print(f"\n📈 Test de médiane Chi2 (alpha=0.05, seuil=3.841) : H0 rejetée sur {rejected_count}/15 instances ({100*rejected_count/15:.1f}%).", flush=True)

    chart_path = os.path.join(results_dir, "tp3_beausoleil_vs_adapted.png")
    generate_chart(global_stats, chart_path)
Hybrid Metaheuristics for the Single Machine Total Weighted Tardiness Problem (SMTWTP)

A modular, incremental optimization framework designed to solve the Single Machine Total Weighted Tardiness Problem (SMTWTP), a strongly NP-hard combinatorial scheduling problem ($1 \mid \mid \sum w_j T_j$).

Developed as part of a Master's / Engineering module in Metaheuristics and Combinatorial Optimization, this repository implements and benchmarks four progressive generations of approximate methods—from constructive heuristics to an adapted Tabu Search with Path Relinking and a Reinforcement Learning-guided Genetic Algorithm.

📋 Table of Contents

Problem Formulation

Key Algorithmic Highlights

Repository Architecture

Methodology & Implemented Algorithms

Experimental Protocol & Statistical Validation

Getting Started

Author

🎯 Problem Formulation

Given a set $J = \{1, 2, \dots, n\}$ of $n$ independent jobs to be processed without preemption on a single critical machine, each job $j \in J$ is characterized by:

$p_j > 0$: processing time,

$d_j \ge 0$: due date,

$w_j > 0$: unit tardiness penalty (weight).

The objective is to find a permutation $\pi = [\pi_1, \pi_2, \dots, \pi_n]$ that minimizes the total weighted tardiness:

$$\min Z(\pi) = \sum_{j=1}^{n} w_j T_j = \sum_{j=1}^{n} w_j \max(0, C_j - d_j)$$

where $C_{[k]} = C_{[k-1]} + p_{[k]}$ is the completion time of the job in position $k$ ($C_{[0]} = 0$). For $n = 100$ jobs, the search space contains $100! \approx 9.33 \times 10^{157}$ feasible sequences, making exact enumeration intractable.

⚡ Key Algorithmic Highlights

$O(1)$ Delta-Evaluation (FastSMWTPEvaluator): Uses prefix caching of completion times and cumulative weighted tardiness to evaluate Insert, Swap, and Exchange neighborhood moves incrementally without copying arrays.

Domain-Specific Initialization (WMDD): Implements the dynamic Weighted Modified Due Date dispatching rule ($\text{WMDD}_j(t) = \frac{\max(p_j,\, d_j - t)}{w_j}$) in $O(n^2)$ time.

Adapted Tabu Search + Path Relinking: Enhances Beausoleil's (2002) baseline with WMDD initialization, Insert moves, dynamic tabu tenure ($L \in [5, 15]$), global aspiration, 3-way circular diversification, VND polishing, and Path Relinking over an elite pool ($K=3$).

Hybrid GA + Q-Learning (Bonus): Integrates a tabular Q-Learning agent to dynamically select crossover and memetic operators, overcoming premature convergence under a strict low mutation rate ($p_m = 0.05$).

Parallel Benchmarking: Leverages Python's ProcessPoolExecutor for multi-core execution across OR-Library instances.

📂 Repository Architecture

├── data/
│   ├── wt100.txt                # OR-Library benchmark (125 instances, n = 100 jobs)
│   └── wtopt100.txt             # Best Known Solutions (BKS) reference values
├── core/
│   ├── evaluator.py             # FastSMWTPEvaluator with O(1) prefix-cached delta evaluation
│   └── parser.py                # Instance loader for OR-Library format
├── TP1_Heuristics/
│   └── heuristics.py            # Random, EDD, and dynamic WMDD constructive heuristics
├── TP2_LocalSearch_VNS/
│   ├── local_search.py          # Hill Climbing (First/Best Improvement), Exchange, Swap, Insert
│   └── vns.py                   # Variable Neighborhood Descent (VND) & General VNS (GVNS)
├── TP3_TabuSearch/
│   ├── tabu_search.py           # Reference Beausoleil TS vs. Adapted TS + VND + Path Relinking
│   └── compare_tp3.py           # Ablation study & Beausoleil Chi-Square median test
├── TP4_Bonus/
│   ├── ga_qlearning.py          # Standard GA vs. Hybrid GA + Q-Learning (pm = 0.05)
│   └── compare_bonus.py         # Comparative benchmark & convergence plotting
└── results/
    └── *.csv / *.png            # Experimental logs, statistical tables, and comparison charts


🧠 Methodology & Implemented Algorithms

Phase

Family

Methods & Core Mechanisms

TP1

Constructive Heuristics

Random baseline, Earliest Due Date (EDD), and dynamic Weighted Modified Due Date (WMDD).

TP2

Local Search & VNS

Neighborhood analysis (Exchange, Swap, Insert), Hill Climbing, VND, and GVNS with (k-2) insert shaking and 3-way perturbation.

TP3

Advanced Tabu Search

Baseline: Beausoleil (2002) (EDD + Swap, fixed tenure $L=3$).



Adapted TS: WMDD start + Insert neighborhood + dynamic tenure $L \in [5, 15]$ + frequency penalty + 3-way diversification after 25 stagnant iterations + VND polishing & Path Relinking ($K=3$ elite pool).

TP4 (Bonus)

Evolutionary + RL

Genetic Algorithm ($N=40$, 20% WMDD-seeded, elitism $2$, tournament $k=3$, OX1/PBX crossovers, strict mutation $p_m = 0.05$) coupled with a 3-state / 4-action Q-Learning agent to adaptively balance exploration and memetic intensification.

📊 Experimental Protocol & Statistical Validation

To ensure reproducible and statistically sound conclusions, all experiments follow a rigorous benchmark protocol:

Benchmark Dataset: 15 instances randomly sampled (seed=42) from the 125 wt100.txt instances ($n = 100$) covering varying tardiness factors ($\tau$) and due-date ranges ($RDD$).

Repetitions: $k = 11$ independent runs per instance and per algorithm.

Performance Metrics:

Minimum ($f_{\min}$), Median ($f_{\text{med}}$), and Maximum ($f_{\max}$) total weighted tardiness.

Average Relative Percentage Deviation from Best Known Solutions:


$$\text{RPD (\%)} = 100 \times \frac{f - f_{\text{BKS}}}{f_{\text{BKS}}}$$

Average CPU runtime per run (in seconds).

Non-Parametric Hypothesis Testing (Beausoleil $\chi^2$ Test):

Compares median performance against the reference baseline across the $11 + 11 = 22$ runs per instance at significance level $\alpha = 0.05$ (critical value $\chi^2_{0.05, 1} = 3.841$).

When $\chi^2 \ge 3.841$ (rejected = True), the null hypothesis $H_0$ of equal medians is rejected with $95\%$ confidence, confirming that algorithmic improvements are statistically significant rather than due to random chance.

🚀 Getting Started

Prerequisites

Python 3.8 or higher

matplotlib (optional, for generating convergence and comparison charts)

git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
pip install matplotlib


Running the Benchmarks

Run TP1 & TP2 (Heuristics, VND, and GVNS):

python3 TP1_Heuristics/heuristics.py
python3 TP2_LocalSearch_VNS/vns.py


Run TP3 (Tabu Search Ablation & $\chi^2$ Statistical Validation):

python3 TP3_TabuSearch/compare_tp3.py


Outputs f_min, f_med, f_max, RPD (%), CPU time, and the $\chi^2$ test verdicts (rejected = True/False) into results/.

Run TP4 Bonus (Standard GA vs. Hybrid GA + Q-Learning):

python3 TP4_Bonus/compare_bonus.py


👩‍💻 Author

Yasmine Loussaief — Module: Metaheuristics and Combinatorial Optimization

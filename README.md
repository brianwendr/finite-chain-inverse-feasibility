# Inverse Feasibility of Switching-Cost Differences from Threshold and Policy Observations on Finite Chains

Computational replication materials — Yen-Chun Wen.

Python 3, NumPy 2.3.5 and SciPy 1.17.0 were used. Install the pinned dependencies and run:

    python -m pip install -r requirements.txt
    python replicate_tables.py
    python graph_checks.py
    python queue_extended_audit.py

The final command imports queue_case.py and regenerates its original numerical outputs as well as the new audits. The queue uses published simulation rate inputs in Rezaee and Akbari (2025), Table 4, not field switching records. Costs and policies are illustrative. The original PCG64 seed 260451 is preserved; the new audit uses seeds 0 to 99 and 1,200 accepted uniform rejection draws per seed. The fixed-policy evaluation solves an affine linear system and checks all action gaps at tolerance 1e-8; the original 1,200 labels are cross-checked against value iteration. The confidence interval is Wilson 95%, describing Monte Carlo uncertainty under the specified sampling law only. The negative controls enumerate all 126 single-state action substitutions and compare frozen-score graph and endogenous LP feasibility. The memoryless policy with thresholds (2,5) is an additional diagnostic printed to stdout. All CSVs are generated from code, not external datasets. The included results directory contains the 11 generated CSV files; the scripts regenerate them.

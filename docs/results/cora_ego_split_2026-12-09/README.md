# Cora ego collection - final split (2026-12-09)

Made by `scripts/cora_ego_split.py` (configs/hypstab/cora_ego.toml: 2-hop ego networks, 5-20 nodes, >= 1 removable
edge at 30%, not complete, de-duplicated; split over NODES, seed 20261211, 25 test / 25 validation). Edges were read
from a previous hypstab Cora run's `graph.npz` (edges only; the text features are never read).
`run_info.json` says commit 503dd7d, dirty true: the run used the code of commit 5e79c04 before it was committed.

- `ego_split.npz`: node lists (Cora ids) and edges of every test / validation / train ego network
  (SHA-256 starts with 47759ebc50480dc4; printed by scripts/cora_ego_encoder_sweep.py).
- `leakage_audit.json`: shared nodes / edges / node pairs between the groups - all 0.
- `overlap.json`: overlap inside each group, and of the new test / validation graphs with the groups of the
  DISCARDED first split (paths in it point to Claude's sandbox).
- `structure.json`: training groups vs VALIDATION only; the test graphs' structure is not measured.

886 training graphs (200 identical to their ego network in the full graph, 686 truncated by the deletion of the
519 test / validation nodes), 25 validation, 25 test.

DISCARDED first split (seed 20261210, 25/25 and 50/50): its test graphs' structure had been compared while choosing
the group sizes, so a new split was drawn with a seed fixed in advance (students 2026-12-09 18:44). The new test
graphs still share 112 of their 279 nodes (2 identical graphs) with the groups looked at in the old 25/25 split.

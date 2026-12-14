# Provenance of centres_100

The first run (run_info.json) ran while scripts/hepth_oracle_check.py was a NEW, untracked file, so its code
hash did not cover that script (second chat 2026-12-14). The check was run again from a clean checkout of commit
c6c2713 (no uncommitted changes; rerun_clean_run_info.json): oracle_rows.csv and oracle_summary.csv are
byte-identical to the first run's (SHA-256 3eec8cbefc82... and f943f519bbbe...).

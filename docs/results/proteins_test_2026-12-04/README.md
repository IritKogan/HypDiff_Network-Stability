# PROTEINS first test run, 2026-12-03/04

104 test graphs (read for the first time in this run), 50 nested damage series, levels 10 / 20 / 30%, K 100.
Settings fixed in config [test_run] before the run (commit 1d588f7). Repairs made on the Blackwell laptop
(RTX PRO 500), run_info.json: commit 1d588f7, dirty false. Started 2026-12-03 18:37 UTC, ~10 h.
`python scripts/proteins_test_run.py --run --zip`; analysis `python scripts/proteins_test_run.py --analyse DIR` (CPU).

- test_run_report.txt / test_run_summary.json: the pre-set analysis.
- config.toml, run_info.json, graphs.json: copied from the run folder.
- edge_pe.csv (9.4 MB, p_e per removed edge, method and level) and the zip (test_run.zip, 325 MB, every repair)
  are kept outside git.

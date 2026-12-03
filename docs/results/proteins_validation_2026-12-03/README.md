# PROTEINS validation analyses, 2026-12-03

Validation graphs only (103); test graphs never read. Repairs made on the GTX 1660 Ti laptop with commit a3bf79a
(`python scripts/proteins_confirm.py --run --zip`; run_info.json says `dirty: true` - to be checked with `git status`
on that laptop). The zip itself (proteins_confirmation.zip, 12.5 MB, every repair's added edges) is kept outside git.

- confirmation_report.txt / confirmation_summary.json: `python scripts/proteins_confirm.py --analyse DIR`
  (pre-set tests of 2026-12-03; config [confirmation]).
- diverse_baseline_report.txt / diverse_baseline_summary.json: `python scripts/proteins_diverse_baseline.py --input DIR`
  (duplicates, diverse baseline without diffusion, calibration; config [diverse_baseline]; code be728b6).
- run_info.json, damage_duplicates.json: copied from the run folder.

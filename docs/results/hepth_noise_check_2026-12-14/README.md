# Zero-noise coordinates and start offset (2026-12-14)

120 validation examples (6 windows x 2 attacks x 2 series x 5 centres, 30 %), CN encoder
(/tmp/cnfull/hepth_pilot_cn_encoder, the 2026-12-13 run), both community rules, max_iter 300; computed with
hepth_diffusion.start_gap (code of the commit that adds this folder). start_gap_validation_120.csv = one row per
example and rule; summary.json = median / p90 / max over examples.

- A coordinate gets NO noise at any t when its sign sgn(logmap0(centre)) is 0. Share of such coordinates: median
  0.38 (k = 3) / 0.52 (per_size_capped). Share of centre coordinates exactly 0: 0.46 / 0.54.
- In those coordinates both tangent vectors (condition and target, before standardisation) are 0 in at least
  99.7 % of them in every example (centre node: at least 98.5 %); so condition = target there (both -mean / std
  after standardisation, not 0). Exceptions: 6 (k = 3) / 20 (per_size_capped) of 120 examples have some zero-noise
  coordinate with a non-zero offset; the largest offsets are in neighbourhoods of 6-7 nodes.
- offset_ratio = a^2 (c0 - x0)^2 / (s^2 (1 - 2/pi)) over coordinates WITH noise: a ratio of squared offset to
  variance, not a distance in standard deviations; necessary, not sufficient, for the start to look like training.
  Centre node, k = 3: median 1.41 at t* = 100, 0.16 at t* = 300 (p90 8.4 / 0.98).

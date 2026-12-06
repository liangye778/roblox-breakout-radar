# Undervisited Radar — Rank the Next Roblox Breakout

Offline forecaster: reads one Roblox game snapshot and writes a ranked
shortlist (at most 10 ids) of the games under 25,000 total visits most
likely to pass 100,000 visits within the next 30 days.

## Run

```sh
python3 main.py            # reads /input/<id>.in, writes /output/<id>.out
python3 main.py in.json out.json   # explicit paths (also works via stdin/stdout)
```

Python 3.13, standard library only, no network, deterministic
(~50 ms per snapshot, limit 2 s).

## Method

- **Robust level**: Theil–Sen log-linear trend of winsorized daily visits
  (single-day spikes capped at 3× the median), evaluated at the last day.
  Spike days that fade within days no longer inflate the level.
- **Growth**: trend slope, shrunk only when the log-linear fit is noisy,
  capped at 24%/day. Shrink starts once the residual sd exceeds 0.18
  and reaches zero above ~0.53 (retuned 2026-12-06: 10.0593 → 10.2101).
  Smooth, sustained two-week growth is the signal;
  one-week jumps and spikes are not.
- **Projection**: daily visits keep growing for ~17 days (stretched a
  little by favorites share and session length — the sim's "staying
  power"), then flatten; summed over 30 days.
- **New launches** (≤4 nonzero days) have no usable slope and are treated
  as lottery tickets: expected gain is a multiple of the last day's visits,
  weighted by retention quality (favorites share × session length), the
  same quality factor used for older games.
- **Ranking**: P(breakout) from projected gain vs. the gap to 100,000;
  the number of picks k maximizes the expected checker score, so quiet
  weeks get 1–3 picks and viral weeks get 10. The output is empty when
  the week looks like a no-breakout week (established games drifting down,
  no dominant candidate, and few expected breakouts overall).

## Validation (kit's official checker, bar 0.4)

13/13 public examples pass — 100/100 dev points:

| case | score | picks |
| --- | --- | --- |
| ex1 | 1.00 | 1 |
| p01–p02 (quiet) | 0.61 | 1 |
| p03 | 0.77 | 3 |
| p04 | 0.72 | 3 |
| p05–p06 (normal) | 0.55–0.59 | 5 |
| p07–p09 (viral) | 0.70–0.75 | 10 |
| p10–p12 (no breakout) | 1.00 | 0 (empty) |

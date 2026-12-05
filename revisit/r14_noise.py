"""r14 — How much of the life cycle could be small-count noise?

Random noise in county rates pulls any correlation between them toward zero,
and the noise is largest when deaths are few: in 1999-2000 (a two-year window
with low overdose rates) far more than in 2022-24. So part of the rise to
2007-09 could come from counts growing rather than maps converging, and part
of the rebound too.

Each county's log rate has a Poisson sampling variance of about 1/deaths. The
reliability of a cause's log rates in a sample is the share of their variance
across counties that is not that noise, 1 - mean(1/deaths) / var(log rate),
and the Pearson correlation of log rates divided by the square root of the
two reliabilities estimates the correlation the underlying rates would show
(Spearman's correction for attenuation). Same samples as r02.

Writes out/revisit/r14_noise.csv
"""
import numpy as np
import pandas as pd
from scipy import stats

from common import OUT, county_shapes
from r02_life_cycle import PAIRS
from r12_map_memory import reliability
from wonder import WINDOWS, county


def main():
    conus = set(county_shapes().fips)
    causes = {c for p in PAIRS for c in p}
    data = {w: {c: county(c, w).query("deaths >= 10 and fips in @conus") for c in causes} for w in WINDOWS}

    def pair_frame(w, a, b):
        return data[w][a].merge(data[w][b], on="fips", suffixes=(f"_{a}", f"_{b}"))

    rows = []
    for a, b in PAIRS:
        panel = set.intersection(*[set(pair_frame(w, a, b).fips) for w in WINDOWS])
        for w in WINDOWS:
            for sample in ["window", "panel"]:
                f = pair_frame(w, a, b)
                if sample == "panel":
                    f = f[f.fips.isin(panel)]
                x, y = np.log(f[f"rate_{a}"].to_numpy()), np.log(f[f"rate_{b}"].to_numpy())
                rel_a = reliability(x, f[f"deaths_{a}"].to_numpy())
                rel_b = reliability(y, f[f"deaths_{b}"].to_numpy())
                r_log = stats.pearsonr(x, y)[0]
                rows.append({
                    "pair": f"{a} x {b}", "window": w, "sample": sample, "n": len(f),
                    "median_deaths_a": float(np.median(f[f"deaths_{a}"])), "median_deaths_b": float(np.median(f[f"deaths_{b}"])),
                    "reliability_a": rel_a, "reliability_b": rel_b,
                    "spearman": stats.spearmanr(x, y)[0], "r_log": r_log,
                    "r_log_corrected": r_log / np.sqrt(rel_a * rel_b),
                })
                r = rows[-1]
                print(f"{a} x {b:<9} {w}  {sample:<6} n={len(f):>4}  reliability {rel_a:.2f}/{rel_b:.2f}  "
                      f"rho {r['spearman']:+.2f}  r_log {r_log:+.2f}  corrected {r['r_log_corrected']:+.2f}")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "r14_noise.csv", index=False)


if __name__ == "__main__":
    main()

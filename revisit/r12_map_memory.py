"""r12 — Which maps move: each cause's county pattern compared with itself.

For each cause, on the contiguous-US counties with >= 10 deaths of that cause
in all nine windows: the Spearman correlation of each window's county rates
with the first window (1999-2000), with the peak-overlap window (2007-09) and
with the window before it.

Adjacent windows set the yardstick. Two windows of an unchanged map still
differ by chance, because counts of 10 to 100 deaths are noisy, so a
correlation with the first window that stays near the adjacent-window level
means the map has not moved beyond noise.

A second reading corrects for that noise directly. A county's log rate has a
sampling variance of about 1/deaths (Poisson), so the share of the variance
across counties that is real, the reliability, is
1 - mean(1/deaths) / var(log rate). The Pearson correlation of log rates
divided by the square root of the two windows' reliabilities estimates the
correlation of the underlying rates.

Writes out/revisit/r12_map_memory.csv
"""
import numpy as np
import pandas as pd
from scipy import stats

from common import OUT, county_shapes
from wonder import PRIMARY, WINDOWS, county

FIRST, PEAK = WINDOWS[0], "2007-2009"


def reliability(log_rate: np.ndarray, deaths: np.ndarray) -> float:
    """Share of the across-county variance of log rates that is not Poisson noise."""
    return 1 - np.mean(1 / deaths) / np.var(log_rate, ddof=1)


def main():
    conus = set(county_shapes().fips)
    rows = []
    for cause in PRIMARY:
        d = {w: county(cause, w).query("deaths >= 10 and fips in @conus").set_index("fips") for w in WINDOWS}
        panel = sorted(set.intersection(*[set(f.index) for f in d.values()]))
        d = {w: f.loc[panel] for w, f in d.items()}
        logr = {w: np.log(f.rate.to_numpy()) for w, f in d.items()}
        rel = {w: reliability(logr[w], d[w].deaths.to_numpy()) for w in WINDOWS}
        for i, w in enumerate(WINDOWS):
            r_log = stats.pearsonr(logr[FIRST], logr[w])[0]
            rows.append({
                "cause": cause, "window": w, "n": len(panel),
                "rho_vs_first": stats.spearmanr(d[FIRST].rate, d[w].rate)[0],
                "rho_vs_peak": stats.spearmanr(d[PEAK].rate, d[w].rate)[0],
                "rho_vs_previous": stats.spearmanr(d[WINDOWS[i - 1]].rate, d[w].rate)[0] if i else np.nan,
                "reliability": rel[w],
                "r_log_vs_first": r_log,
                # (a window against itself shares its own noise; no correction applies)
                "r_log_vs_first_corrected": r_log / np.sqrt(rel[FIRST] * rel[w]) if i else np.nan,
            })
            r = rows[-1]
            print(f"{cause:<9} {w}  n={r['n']:>4}  vs first {r['rho_vs_first']:.2f}  vs peak {r['rho_vs_peak']:.2f}  "
                  f"vs previous {r['rho_vs_previous']:.2f}  reliability {r['reliability']:.2f}  "
                  f"corrected vs first {r['r_log_vs_first_corrected']:.2f}")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "r12_map_memory.csv", index=False)


if __name__ == "__main__":
    main()

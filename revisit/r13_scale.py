"""r13 — Two scales: within states and between them.

A county correlation mixes two questions: within a state, do the counties
with more suicide also have more overdose; and across states, do the states
with more suicide have more overdose? Section 4.6 works at the second scale,
where the suicide-overdose correlation turned negative (-0.37 in 2020) while
the county correlation never did.

For each window, sample and pair, on log county rates: the covariance across
counties splits exactly into a within-state part (each county against its
state's mean) and a between-state part (each county's state mean against the
overall mean); so do the two variances (Robinson's 1950 decomposition of an
ecological correlation). Reported: the total, within-state and between-state
correlations, and the share of the total covariance that lies between
states. A state with one county in a sample contributes nothing within.

Same samples as r02: counties with >= 10 deaths of both causes in the window
(window sample), or in all nine windows (panel).

Writes out/revisit/r13_scale.csv
"""
import numpy as np
import pandas as pd

from common import OUT, county_shapes
from r02_life_cycle import PAIRS
from wonder import WINDOWS, county


def decompose(x: np.ndarray, y: np.ndarray, state: np.ndarray) -> dict:
    df = pd.DataFrame({"x": x, "y": y, "s": state})
    m = df.groupby("s")[["x", "y"]].transform("mean")
    xw, yw = df.x - m.x, df.y - m.y            # within states
    xb, yb = m.x - df.x.mean(), m.y - df.y.mean()  # between states, one entry per county
    cw, cb = np.mean(xw * yw), np.mean(xb * yb)
    vxw, vyw, vxb, vyb = np.mean(xw**2), np.mean(yw**2), np.mean(xb**2), np.mean(yb**2)
    return {
        "r_total": (cw + cb) / np.sqrt((vxw + vxb) * (vyw + vyb)),
        "r_within": cw / np.sqrt(vxw * vyw),
        "r_between": cb / np.sqrt(vxb * vyb),
        "between_share_of_cov": cb / (cw + cb),
        "states": df.s.nunique(),
        "states_with_2plus": int((df.s.value_counts() >= 2).sum()),
    }


def main():
    conus = set(county_shapes().fips)
    data = {w: {c: county(c, w).query("deaths >= 10 and fips in @conus") for c in {c for p in PAIRS for c in p}}
            for w in WINDOWS}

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
                r = decompose(np.log(f[f"rate_{a}"].to_numpy()), np.log(f[f"rate_{b}"].to_numpy()), f.fips.str[:2].to_numpy())
                rows.append({"pair": f"{a} x {b}", "window": w, "sample": sample, "n": len(f), **r})
                print(f"{a} x {b:<9} {w}  {sample:<6} n={len(f):>4}  total {r['r_total']:+.2f}  "
                      f"within {r['r_within']:+.2f}  between {r['r_between']:+.2f}  "
                      f"between share {r['between_share_of_cov']:+.2f}")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "r13_scale.csv", index=False)


if __name__ == "__main__":
    main()

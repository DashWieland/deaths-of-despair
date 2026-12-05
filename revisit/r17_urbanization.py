"""r17 — The life cycle with rural America put back.

Every county result uses counties with >= 10 deaths of both causes, which
leaves out most small rural counties, early windows most of all. WONDER can
also count deaths by state x NCHS 2013 urban-rural class (six levels, from
large central metro to noncore): units big enough that almost none is
suppressed, which together cover every county in the country.

For each window: the suicide x overdose and suicide x liver correlations
across those units (units with >= 10 deaths of both causes; contiguous US),
the share of the US population they cover, the same split into within-state
and between-state parts as r13, and the suicide x overdose correlation
within each urban-rural class across states (each class taken separately,
so it cannot come from metro-versus-rural differences).

Rates are crude, as in the county analysis: WONDER gives no age-adjusted
rates when results are grouped by urbanization.

Writes out/revisit/r17_urbanization.csv
"""
import numpy as np
import pandas as pd
from scipy import stats

from functools import cache

from agestd import _census_age
from common import OUT
from r13_scale import decompose
from wonder import FIPS_CROSSWALK, PRIMARY, WINDOWS, WONDER, read_export, years

NON_CONUS = {"02", "15"}
PAIRS = [("suicide", "overdose"), ("suicide", "k70")]
CLASSES = {1: "large central metro", 2: "large fringe metro", 3: "medium metro", 4: "small metro",
           5: "micropolitan", 6: "noncore"}


def _code(d: pd.DataFrame) -> str:
    return next(c for c in d.columns if "Urbanization Code" in c)


@cache
def census_units(window: str) -> pd.Series:
    """Person-years by state x 2013 class from the Census county estimates.

    WONDER prints "Not Available" for every population grouped by urbanization
    after 2021, so those windows take their denominators from here: each
    county's 2013 class from WONDER (urban/county_classes.tsv), its people from
    the Census estimates used for age adjustment. Connecticut is left out, as
    in the county analysis: it has no county estimates after 2021.
    """
    c = read_export(WONDER / "urban" / "county_classes.tsv")
    cls = pd.Series(pd.to_numeric(c[_code(c)], errors="coerce").to_numpy(),
                    index=c["County Code"].str.zfill(5).replace(FIPS_CROSSWALK)).dropna()
    pop = _census_age().groupby(["fips", "year"])["pop"].sum().reset_index()
    pop = pop[pop.year.isin(years(window)) & pop.fips.isin(cls.index) & ~pop.fips.str.startswith("09")]
    return pop.assign(state=pop.fips.str[:2], urban=pop.fips.map(cls).astype(int)).groupby(["state", "urban"])["pop"].sum()


def units(cause: str, window: str) -> pd.DataFrame:
    d = read_export(WONDER / "urban" / f"{cause}_{window}.tsv")
    d = d.assign(state=d["State Code"].astype(str).str.zfill(2), urban=pd.to_numeric(d[_code(d)], errors="coerce"))
    d = d[~d.state.isin(NON_CONUS) & d.urban.isin(CLASSES)]
    if d.Population.isna().all():
        cp = census_units(window)
        d = d.assign(Population=[cp.get((s, int(u)), np.nan) for s, u in zip(d.state, d.urban)])
    d = d[d.Population > 0]
    return pd.DataFrame({"state": d.state, "urban": d.urban.astype(int), "deaths": d.Deaths,
                         "population": d.Population}).assign(rate=lambda x: 1e5 * x.deaths / x.population)


def check_denominators(window: str = "2019-2021") -> float:
    """Census person-years against WONDER's own populations where both exist."""
    w = units("suicide", window).set_index(["state", "urban"]).population
    c = census_units(window).reindex(w.index)
    ratio = (c / w).dropna()
    print(f"Census / WONDER population, {window}, {len(ratio)} units: median {ratio.median():.4f}, "
          f"range {ratio.min():.3f} to {ratio.max():.3f}")
    return float(ratio.median())


def main():
    check_denominators()
    rows = []
    for w in WINDOWS:
        data = {c: units(c, w) for c in PRIMARY}
        us_pop = data["suicide"].population.sum()
        for a, b in PAIRS:
            m = data[a].merge(data[b], on=["state", "urban"], suffixes=(f"_{a}", f"_{b}"))
            m = m[(m[f"deaths_{a}"] >= 10) & (m[f"deaths_{b}"] >= 10)]
            dec = decompose(np.log(m[f"rate_{a}"].to_numpy()), np.log(m[f"rate_{b}"].to_numpy()), m.state.to_numpy())
            row = {"pair": f"{a} x {b}", "window": w, "units": len(m), "pop_share": m[f"population_{a}"].sum() / us_pop,
                   "spearman": stats.spearmanr(m[f"rate_{a}"], m[f"rate_{b}"])[0],
                   "r_within_state": dec["r_within"], "r_between_state": dec["r_between"]}
            for k, name in CLASSES.items():
                g = m[m.urban == k]
                row[f"spearman_{name.replace(' ', '_')}"] = stats.spearmanr(g[f"rate_{a}"], g[f"rate_{b}"])[0] if len(g) >= 15 else np.nan
            rows.append(row)
            print(f"{a} x {b:<9} {w}  units={len(m):>3}  covering {row['pop_share']:.0%}  rho {row['spearman']:+.2f}  "
                  f"within {dec['r_within']:+.2f}  between {dec['r_between']:+.2f}  "
                  f"noncore {row['spearman_noncore']:+.2f}  large central {row['spearman_large_central_metro']:+.2f}")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "r17_urbanization.csv", index=False)


if __name__ == "__main__":
    main()

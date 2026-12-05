"""r15 — Did unnamed drugs bend the drug waves?

Many overdose death certificates name no specific drug (only T50.9, "other
and unspecified drugs"), and how often that happens has differed widely by
state, with the medical-examiner or coroner system (Ruhm 2018). A state that
rarely names drugs shows low rates for every drug, so if naming tracked the
suicide map, it could bend the drug-by-drug correlations of r11.

From WONDER's multiple-cause databases, state x year: drug-overdose deaths
(CDC definition) that name at least one specific drug (any of T36-T49,
T50.0-T50.8), divided by all drug-overdose deaths, is the specification
rate. Then, year by year:

1. the Spearman correlation across states between the specification rate
   and the age-adjusted suicide rate (if near zero, naming cannot be what
   tied a drug to the suicide map);
2. r11's correlation of each drug with suicide, recomputed on the states
   that named a drug in at least 80% of their overdose deaths that year.

D77 through 2017 and D157 from 2018, as in r11.

Writes out/revisit/r15_specification.csv and out/revisit/r15_corr.csv
"""
import numpy as np
import pandas as pd
from scipy import stats

from common import OUT
from r09_recent_waves import FIPS_STATE
from r11_drug_waves import DRUGS, state_series
from wonder import WONDER, read_export

THRESHOLD = 0.80


def specified() -> pd.DataFrame:
    parts = []
    for db, keep in [("d77", lambda y: y <= 2017), ("d157", lambda y: y >= 2018)]:
        d = read_export(WONDER / "state" / f"specified_{db}.tsv")
        d["year"] = d["Year Code"].astype(int)
        d = d[d.year.map(keep)]
        d["state"] = d["State Code"].astype(str).str.zfill(2).map(FIPS_STATE)
        parts.append(d[["state", "year", "Deaths"]].rename(columns={"Deaths": "specified"}))
    return pd.concat(parts, ignore_index=True).dropna(subset=["state"])


def main():
    total = state_series("overdose_ucd")[["state", "year", "deaths"]]
    spec = specified().merge(total, on=["state", "year"])
    spec["share"] = spec.specified / spec.deaths
    suicide = state_series("suicide_ucd").set_index(["state", "year"]).aar.rename("suicide")

    corr = []
    for year, g in spec.set_index(["state", "year"]).join(suicide).dropna(subset=["share", "suicide"]).groupby(level="year"):
        corr.append({"measure": "specification_rate", "year": year, "states": len(g),
                     "spearman_all": stats.spearmanr(g.share, g.suicide)[0], "states_named": np.nan,
                     "spearman_named": np.nan})
    named = spec[spec.share >= THRESHOLD].set_index(["state", "year"]).index
    for name in DRUGS + ["overdose_ucd"]:
        x = state_series(name).set_index(["state", "year"]).aar.rename("x")
        m = pd.concat([suicide, x], axis=1, join="inner").dropna()
        for year, g in m.groupby(level="year"):
            if len(g) < 20:
                continue
            h = g[g.index.isin(named)]
            corr.append({"measure": name, "year": year, "states": len(g),
                         "spearman_all": stats.spearmanr(g.suicide, g.x)[0], "states_named": len(h),
                         "spearman_named": stats.spearmanr(h.suicide, h.x)[0] if len(h) >= 20 else np.nan})
    corr = pd.DataFrame(corr)

    OUT.mkdir(parents=True, exist_ok=True)
    spec.to_csv(OUT / "r15_specification.csv", index=False)
    corr.to_csv(OUT / "r15_corr.csv", index=False)
    pd.set_option("display.width", 220)
    yearly = spec.groupby("year").agg(us_share=("specified", "sum"), deaths=("deaths", "sum"),
                                      states_below=("share", lambda s: int((s < THRESHOLD).sum())))
    yearly["us_share"] = yearly.us_share / yearly.deaths
    print(f"Share of overdose deaths naming a specific drug, and states below {THRESHOLD:.0%}:")
    print(yearly[["us_share", "states_below"]].round(3).to_string())
    print("\nLowest-naming states, 1999-2012 average:")
    early = spec[spec.year <= 2012].groupby("state").share.mean().sort_values()
    print(early.head(8).round(2).to_string())
    print("\nSpearman with suicide, all states vs states naming a drug in >= 80% of deaths:")
    piv = corr[corr.measure != "specification_rate"].pivot(index="year", columns="measure",
                                                             values=["spearman_all", "spearman_named"])
    print(piv.round(2).to_string())
    print("\nSpecification rate vs suicide rate across states:")
    print(corr[corr.measure == "specification_rate"].set_index("year").spearman_all.round(2).to_string())


if __name__ == "__main__":
    main()

"""r10 — Who the deaths reached: national age-adjusted rates by race and ethnicity.

Case & Deaton's population was white non-Hispanic adults in midlife. This asks
whether the three causes stayed concentrated there. From WONDER's national
tables grouped by year, race, Hispanic origin and ICD-10 code: a cause's
age-adjusted rate is the sum of its codes' age-adjusted rates (direct
standardisation is additive across causes within one population). Suppressed
code cells (1-9 deaths) drop out, a slight undercount that matters only for
the smallest groups.

Groups: non-Hispanic people of each race, and Hispanic people of any race
(from separate tables grouped by Hispanic origin alone, since age-adjusted
rates do not add across races). Overdose uses CDC's standard definition here
(X40-X44, X60-X64, X85, Y10-Y14) so it can be compared with CDC's published
figures.

Writes out/revisit/r10_race.csv
"""
import pandas as pd

from common import OUT
from wonder import WONDER, read_export

OVERDOSE_CDC = {"X40", "X41", "X42", "X43", "X44", "X60", "X61", "X62", "X63", "X64", "X85",
                "Y10", "Y11", "Y12", "Y13", "Y14"}
CAUSES = {
    "suicide": lambda c: "X60" <= c[:3] <= "X84",
    "overdose_cdc": lambda c: c[:3] in OVERDOSE_CDC,
    "k70": lambda c: c[:3] == "K70",
}
RACE_COLS = {"race_d77.tsv": "Race", "race_d158.tsv": "Single Race 6"}
# Hispanic people of any race: tables grouped by Hispanic origin, not race.
HISPANIC = ["hispanic_d77.tsv", "hispanic_d158.tsv"]


def main():
    frames = []
    for fname in [*RACE_COLS, *HISPANIC]:
        path = WONDER / "national" / fname
        if not path.exists():
            print(f"(skipping {fname}: not downloaded yet)")
            continue
        d = read_export(path)
        if fname in RACE_COLS:
            d = d[d["Hispanic Origin"] == "Not Hispanic or Latino"]
            d["group"] = "NH " + d[RACE_COLS[fname]]
        else:
            d = d[d["Hispanic Origin"] == "Hispanic or Latino"]
            d["group"] = "Hispanic"
        d["year"] = d["Year Code"].astype(int)
        for cause, pick in CAUSES.items():
            s = d[d["Cause of death Code"].map(pick)]
            g = s.groupby(["year", "group"]).agg(aar=("Age Adjusted Rate", "sum"), deaths=("Deaths", "sum"),
                                                 suppressed_cells=("suppressed", "sum"))
            frames.append(g.assign(cause=cause, source=fname).reset_index())
    df = pd.concat(frames, ignore_index=True)
    # Where the two databases overlap (2018-2020), keep the single-race table,
    # as CDC does from 2018. The order is explicit because sorting by file name
    # would put "race_d158" before "race_d77" and keep the bridged-race rows.
    df = (df.assign(_order=df["source"].str.contains("d158").astype(int))  # d77 first, d158 last
            .sort_values(["_order", "cause", "group", "year"], kind="stable")
            .drop_duplicates(["year", "group", "cause"], keep="last")
            .drop(columns="_order")
            .sort_values(["cause", "group", "year"], kind="stable"))
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "r10_race.csv", index=False)
    pd.set_option("display.width", 220)
    for cause in CAUSES:
        w = df[df.cause == cause].pivot(index="year", columns="group", values="aar")
        keep = [c for c in w.columns if c == "Hispanic" or c.split(" ", 1)[1] in
                ("White", "Black or African American", "American Indian or Alaska Native", "Asian")]
        print(f"\n{cause}: age-adjusted deaths per 100,000")
        print(w[keep].round(1).to_string())


if __name__ == "__main__":
    main()

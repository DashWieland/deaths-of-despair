"""r16 — Who died where: overdose by census region, race and Hispanic origin.

Sections 4.4 and 4.7 tell two stories separately: the West's overdose rate
rose to the highest of the four regions, and Black and American Indian rates
rose past the white rate. This joins them: national WONDER tables of
drug-overdose deaths (CDC definition) grouped by census region, year, race
and Hispanic origin, with WONDER's age-adjusted rates.

Groups: non-Hispanic white, Black, American Indian or Alaska Native, and
Asian (with Pacific Islanders before 2018, under bridged race), and Hispanic
people of any race (a separate table, since rates do not add across races).
D77 (bridged race) through 2017 and D158 (single race) from 2018, as in r10.

Writes out/revisit/r16_race_region.csv
"""
import pandas as pd

from common import OUT
from wonder import WONDER, read_export

RACE = {"d77": "Race", "d158": "Single Race 6"}
KEEP = {"d77": lambda y: y <= 2017, "d158": lambda y: y >= 2018}


def load() -> pd.DataFrame:
    parts = []
    for db, race_col in RACE.items():
        r = read_export(WONDER / "national" / f"region_race_{db}.tsv")
        r = r[r["Hispanic Origin"] == "Not Hispanic or Latino"].assign(group="NH " + r[race_col])
        h = read_export(WONDER / "national" / f"region_hispanic_{db}.tsv")
        h = h[h["Hispanic Origin"] == "Hispanic or Latino"].assign(group="Hispanic")
        for d in (r, h):
            d = d.assign(year=d["Year Code"].astype(int), region=d["Census Region"].str.replace(r"^Census Region \d+: ", "", regex=True))
            d = d[d.year.map(KEEP[db])]
            parts.append(d[["region", "year", "group", "Deaths", "Population", "Age Adjusted Rate", "suppressed"]])
    out = pd.concat(parts, ignore_index=True)
    return out.rename(columns={"Deaths": "deaths", "Population": "population", "Age Adjusted Rate": "aar"})


def main():
    d = load().sort_values(["region", "group", "year"], kind="stable")
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "r16_race_region.csv", index=False)
    pd.set_option("display.width", 220)
    groups = ["NH White", "NH Black or African American", "NH American Indian or Alaska Native", "Hispanic"]
    for year in (2013, 2019, 2022, 2024):
        print(f"\nOverdose deaths per 100,000 (age-adjusted), {year}:")
        print(d[(d.year == year) & d.group.isin(groups)].pivot(index="region", columns="group", values="aar").round(1).to_string())
    share = d[d.group.isin(groups)].pivot_table(index=["region", "year"], columns="group", values="deaths", aggfunc="sum")
    share = share.div(share.sum(axis=1), axis=0)
    print("\nShare of the region's overdose deaths in these four groups, by group:")
    print(share.loc[(slice(None), [2013, 2019, 2023]), :].round(2).to_string())


if __name__ == "__main__":
    main()

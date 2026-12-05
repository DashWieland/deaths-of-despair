"""Exploratory: two concept sketches for a single visualization (not part of run_all).

Concept 1, "the drift": collapse the map onto its east-west axis and use the
other axis for time (a Hovmoller diagram). Each year is one strip of the
country, west to east; years stack downward. State annual rates are spread
along longitude by where each state's people live (county centroids weighted
by population), then averaged within 1.5-degree bins. Overdose is the colour
field; suicide appears as contour lines.

Concept 2, "the loop": a connected scatter, year by year, of how high overdose
deaths were (y) against how closely their state geography matched suicide's (x).

Writes figures/concepts/*.png
"""
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from agestd import _census_age
from common import OUT, ROOT, county_shapes
from r09_recent_waves import FIPS_STATE
from r11_drug_waves import state_series

FIG = ROOT / "figures" / "concepts"
BIN = 1.5
DRUGS = {"rx_opioids": ("prescription-type opioids", "#b8860b"), "heroin": ("heroin", "#2166ac"),
         "synthetic_opioids": ("fentanyl", "#b2182b"), "psychostimulants": ("methamphetamine", "#4d9221")}


def county_longitudes() -> pd.DataFrame:
    s = county_shapes()
    cent = s.geometry.centroid.to_crs(4326)
    return pd.DataFrame({"fips": s.fips, "lon": cent.x, "state": s.fips.str[:2].map(FIPS_STATE)})


def field(measure: str, geo: pd.DataFrame, pop: pd.DataFrame) -> pd.DataFrame:
    """year x longitude-bin grid of the state rate spread over each state's population."""
    d = state_series(measure).dropna(subset=["aar"])
    rows = []
    for year, g in d.groupby("year"):
        py = pop[pop.year == max(year, 2000)]
        m = geo.merge(py, on="fips").merge(g[["state", "aar"]], on="state")
        m["bin"] = (np.floor(m.lon / BIN) * BIN + BIN / 2).round(2)
        agg = m.groupby("bin").apply(lambda x: np.average(x.aar, weights=x["pop"]))
        national = np.average(m.aar, weights=m["pop"])
        rows.append((agg / national).rename(year))
    return pd.DataFrame(rows)  # index year, columns bins, values = rate / national rate


def sketch_drift(fields: dict):
    od, su = fields["overdose_ucd"], fields["suicide_ucd"]
    bins, years = od.columns.values, od.index.values
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.2), sharey=True)
    # Left: overdose field + suicide contours
    ax = axes[0]
    ax.pcolormesh(bins, years, np.log2(od.values), cmap="Reds", vmin=-0.2, vmax=1.3, shading="nearest")
    cs = ax.contour(bins, years, su.reindex(index=years, columns=bins).values, levels=[1.25, 1.6],
                    colors=["#1b7837", "#1b7837"], linewidths=[1.0, 2.0])
    ax.clabel(cs, fmt={1.25: "suicide 1.25×", 1.6: "1.6×"}, fontsize=7)
    ax.set_title("Overdose above the national rate (red), suicide contours (green)")
    # Right: dominant drug by hue, intensity by that drug's relative rate
    ax = axes[1]
    stack = {k: fields[k].reindex(index=years, columns=bins) for k in DRUGS}
    img = np.ones((len(years), len(bins), 3))
    for i, y in enumerate(years):
        for j, b in enumerate(bins):
            vals = {k: stack[k].iloc[i, j] for k in DRUGS}
            vals = {k: v for k, v in vals.items() if np.isfinite(v)}
            if not vals:
                continue
            # absolute weight: relative rate x that drug's national share that year
            k = max(vals, key=lambda kk: vals[kk] * NATIONAL[kk].get(y, 0))
            strength = np.clip(np.log2(max(vals[k], 1e-3)) / 1.3 + 0.35, 0, 1)
            rgb = np.array(matplotlib.colors.to_rgb(DRUGS[k][1]))
            img[i, j] = 1 - strength * (1 - rgb)
    ax.imshow(img, aspect="auto", extent=[bins[0] - BIN / 2, bins[-1] + BIN / 2, years[-1] + 0.5, years[0] - 0.5])
    ax.contour(bins, years, su.reindex(index=years, columns=bins).values, levels=[1.25, 1.6],
               colors=["#1b7837", "#1b7837"], linewidths=[1.0, 2.0])
    handles = [plt.Line2D([], [], color=c, lw=6, label=l) for l, c in DRUGS.values()]
    ax.legend(handles=handles, fontsize=7, loc="lower left", title="drug driving the excess", title_fontsize=7)
    ax.set_title("Which drug: the waves, with the same suicide contours")
    for ax in axes:
        ax.axvline(-90.2, color="black", lw=0.8, ls="--")
        ax.text(-90.0, years[0] - 0.9, "Mississippi", fontsize=7)
        ax.set_xlabel("longitude (west ← → east)")
        ax.set_ylim(years[-1] + 0.5, years[0] - 0.5)
    axes[0].set_ylabel("year")
    for y, label in [(2010, "OxyContin reformulated"), (2013, "fentanyl in powder heroin"), (2015, "Case & Deaton publish"),
                     (2019, "fentanyl moves west"), (2024, "deaths fall, least in the West")]:
        axes[1].text(bins[-1] + 1.2, y, label, fontsize=7, va="center")
    save(fig, "concept1_drift.png")


def sketch_loop():
    corr = pd.read_csv(OUT / "r11_state_corr.csv")
    waves = pd.read_csv(OUT / "r11_waves.csv")
    x = corr[corr.measure == "overdose_ucd"].set_index("year").spearman
    us = waves[waves.region == "US"].pivot(index="year", columns="measure", values="rate")
    y = us.overdose_ucd.reindex(x.index)
    dom = us[list(DRUGS)].reindex(x.index).idxmax(axis=1)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for (y0, y1) in zip(x.index[:-1], x.index[1:]):
        ax.plot([x[y0], x[y1]], [y[y0], y[y1]], color=DRUGS[dom[y1]][1], lw=2.2, solid_capstyle="round")
    ax.scatter(x, y, s=10, color="black", zorder=3)
    for yr in [1999, 2005, 2009, 2013, 2016, 2020, 2022, 2024]:
        ax.annotate(str(yr), (x[yr], y[yr]), xytext=(6, 2), textcoords="offset points", fontsize=8)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("how closely the overdose map matched the suicide map (ρ across states)")
    ax.set_ylabel("overdose deaths per 100,000 (US)")
    handles = [plt.Line2D([], [], color=c, lw=3, label=l) for l, c in DRUGS.values()]
    ax.legend(handles=handles, fontsize=7, title="leading drug that year", title_fontsize=7, loc="upper left")
    ax.set_title("The loop: more deaths, then a different map, then back")
    save(fig, "concept2_loop.png")


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white", dpi=150)
    plt.close(fig)
    print("wrote", FIG / name)


if __name__ == "__main__":
    geo = county_longitudes()
    pop = _census_age().groupby(["fips", "year"])["pop"].sum().reset_index()
    fields = {m: field(m, geo, pop) for m in ["overdose_ucd", "suicide_ucd", *DRUGS]}
    waves = pd.read_csv(OUT / "r11_waves.csv")
    NATIONAL = {k: waves[(waves.region == "US") & (waves.measure == k)].set_index("year").rate.to_dict() for k in DRUGS}
    sketch_drift(fields)
    sketch_loop()

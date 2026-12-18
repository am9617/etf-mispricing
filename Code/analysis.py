
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib

matplotlib.use("Agg")  # no display needed, just save pngs
import matplotlib.pyplot as plt


# --- config ---

ROOT = Path(__file__).resolve().parent.parent  # project root
DATA = ROOT / "Data"
OUT = ROOT / "Results"
FIG = OUT / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

ETFS = ["SPY", "DIA", "QQQ"]
COLORS = {"SPY": "#2A78D6", "DIA": "#EB6834", "QQQ": "#1BAF7A"}

ABVOL_WINDOW = 250   # ~1 trading year
ABVOL_MIN_DAYS = 60  # need at least this much history
HAC_LAGS = 5         # ~1 trading week

# era dummies: 0 before the date, 1 on/after
MILESTONES = {
    "PostDecimal": "2001-04-09",
    "PostRegNMS": "2007-07-09",
    "HFTera": "2009-01-01",  # approx, no official start date
}
HAC = dict(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})  # newey-west SEs


# --- load + prep ---

def load_data():
    prem = pd.read_csv(DATA / "premiums_daily.csv", parse_dates=["date"])
    vol = pd.read_csv(DATA / "volume_daily.csv", parse_dates=["date"])
    vix = pd.read_csv(DATA / "VIX_daily.csv", parse_dates=["date"])
    return prem, vol, vix


def build_etf_panel(etf, prem, vol, vix):
    """Daily panel for one ETF with all model variables."""
    d = (prem[["date", etf]]
         .merge(vol[["date", f"{etf}_volume"]], on="date")
         .merge(vix, on="date")
         .rename(columns={etf: "premium_pct", f"{etf}_volume": "volume"})
         .dropna()
         .sort_values("date")
         .reset_index(drop=True))

    # % -> bp, absolute value
    d["abs_bp"] = d["premium_pct"].abs() * 100

    # abvol = log(vol) - avg log(vol) over prior 250 days
    # shift(1) so today isn't in its own baseline. 0 = normal, +0.69 = 2x, -0.69 = 0.5x
    log_vol = np.log(d["volume"])
    usual = log_vol.shift(1).rolling(ABVOL_WINDOW, min_periods=ABVOL_MIN_DAYS).mean()
    d["abvol"] = log_vol - usual

    d["year"] = d["date"].dt.year
    for name, start in MILESTONES.items():
        d[name] = (d["date"] >= start).astype(int)

    # drops the first 60 days (no abvol yet)
    return d.dropna(subset=["abvol"]).reset_index(drop=True)


# --- step 1: raw trend ---

def step1_raw_trend(prem):
    rows = {}
    for etf in ETFS:
        s = prem.set_index("date")[etf].dropna().abs() * 100
        g = s.groupby(s.index.year)
        rows[(etf, "avg_abs_bp")] = g.mean()
        rows[(etf, "pct_days_over_10bp")] = g.apply(lambda x: 100 * (x > 10).mean())
    table = pd.DataFrame(rows).round(2)
    table.index.name = "year"
    table.to_csv(OUT / "step1_raw_trend.csv")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for etf in ETFS:
        ax[0].plot(table.index, table[(etf, "avg_abs_bp")], marker="o", ms=3, color=COLORS[etf], label=etf)
        ax[1].plot(table.index, table[(etf, "pct_days_over_10bp")], marker="o", ms=3, color=COLORS[etf], label=etf)
    ax[0].set_title("Average absolute premium to NAV (bp)", loc="left")
    ax[1].set_title("Share of days with |premium| above 10 bp (%)", loc="left")
    for a in ax:
        a.legend(frameon=False); a.grid(axis="y", alpha=0.3); a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "step1_raw_trend.png", dpi=150); plt.close(fig)
    return table


# --- step 2: poisson w/ year FE -> stress-adjusted baselines ---

def step2_year_effects(panels, vix_mean):
    coef_rows, baselines = [], {}
    for etf in ETFS:
        d = panels[etf]

        # C(year) = one dummy (delta) per year, no shared intercept
        # VIX/abvol coefs are shared across all years
        model = smf.glm("abs_bp ~ 0 + C(year) + VIX + abvol", data=d,
                        family=sm.families.Poisson()).fit(**HAC)

        beta, gamma = model.params["VIX"], model.params["abvol"]
        delta = model.params.filter(like="C(year)")
        delta.index = [int(k.split("[")[1].rstrip("]")) for k in delta.index]  # "C(year)[2008]" -> 2008

        # baseline = predicted mispricing on a normal day (avg VIX, abvol = 0)
        baseline = np.exp(delta + beta * vix_mean + gamma * 0)

        # sanity check: baseline should equal raw avg / avg stress multiplier
        mult = np.exp(beta * (d["VIX"] - vix_mean) + gamma * d["abvol"])
        yearly = d.assign(mult=mult).groupby("year").agg(raw=("abs_bp", "mean"), stress_multiplier=("mult", "mean"))
        yearly["delta"] = delta
        yearly["baseline"] = baseline
        assert np.allclose(yearly["raw"] / yearly["stress_multiplier"], yearly["baseline"], rtol=1e-4)
        baselines[etf] = yearly

        coef_rows.append({
            "etf": etf, "days": int(model.nobs),
            "beta_VIX": beta, "se_beta": model.bse["VIX"], "p_beta": model.pvalues["VIX"],
            "gamma_AbVol": gamma, "se_gamma": model.bse["abvol"], "p_gamma": model.pvalues["abvol"],
            "pct_per_VIX_point": 100 * (np.exp(beta) - 1),
            "pct_if_volume_doubles": 100 * (np.exp(gamma * np.log(2)) - 1),
            "fit_corr_squared": np.corrcoef(model.fittedvalues, d["abs_bp"])[0, 1] ** 2,
        })

    coefs = pd.DataFrame(coef_rows).set_index("etf")
    coefs.round(4).to_csv(OUT / "step2_stress_coefficients.csv")
    table = pd.concat(baselines, axis=1).round(3)
    table.to_csv(OUT / "step2_year_baselines.csv")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for a, etf in zip(ax, ETFS):
        y = baselines[etf]
        a.plot(y.index, y["raw"], color="#A8A7A0", lw=1.8, label="Raw (no controls)")
        a.plot(y.index, y["baseline"], color=COLORS[etf], lw=2.4, label="Adjusted to a normal day")
        a.set_title(etf, loc="left", fontweight="bold"); a.legend(frameon=False)
        a.grid(axis="y", alpha=0.3); a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("Average |premium| (bp)")
    fig.tight_layout(); fig.savefig(FIG / "step2_raw_vs_adjusted.png", dpi=150); plt.close(fig)
    return coefs, baselines


# --- step 3: era regression (ols) + poisson check ---

def stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


def step3_era_regression(panels):
    formula = "abs_bp ~ PostDecimal + PostRegNMS + HFTera + VIX + abvol"
    terms = ["PostDecimal", "PostRegNMS", "HFTera", "VIX", "abvol", "Intercept"]
    ols_table, pois_table, staircase = {}, {}, {}

    for etf in ETFS:
        d = panels[etf]

        # main model, coefs in bp
        ols = smf.ols(formula, data=d).fit(**HAC)
        col = {t: f"{ols.params[t]:.2f}{stars(ols.pvalues[t])} ({ols.bse[t]:.2f})" for t in terms}
        col["days"] = int(ols.nobs); col["R2"] = f"{ols.rsquared:.3f}"
        col["share_negative_predictions"] = f"{100 * (ols.fittedvalues < 0).mean():.1f}%"  # ols can go < 0
        ols_table[etf] = col

        # sanity check: each era coef = jump in stress-adjusted era mean
        era = d[["PostDecimal", "PostRegNMS", "HFTera"]].sum(axis=1)  # 0..3
        clean = (d["abs_bp"] - ols.params["VIX"] * d["VIX"] - ols.params["abvol"] * d["abvol"]).groupby(era).mean()
        assert np.allclose(clean.diff().iloc[1:].values,
                           ols.params[["PostDecimal", "PostRegNMS", "HFTera"]].values, atol=1e-6)
        staircase[etf] = clean

        # robustness: same formula as poisson, report as % change
        pois = smf.glm(formula, data=d, family=sm.families.Poisson()).fit(**HAC)
        pois_table[etf] = {t: f"{100 * (np.exp(pois.params[t]) - 1):+.1f}%{stars(pois.pvalues[t])}"
                           for t in ["PostDecimal", "PostRegNMS", "HFTera", "VIX", "abvol"]}

    pd.DataFrame(ols_table).to_csv(OUT / "step3_era_regression_ols.csv")
    pd.DataFrame(pois_table).to_csv(OUT / "step3_era_regression_poisson.csv")
    return pd.DataFrame(ols_table), pd.DataFrame(pois_table)


# --- main ---

def main():
    prem, vol, vix = load_data()
    vix_mean = vix["VIX"].mean()  # "normal day" VIX for baselines
    panels = {etf: build_etf_panel(etf, prem, vol, vix) for etf in ETFS}

    pd.set_option("display.width", 200); pd.set_option("display.max_columns", None)
    print(f"Normal-day VIX (sample average): {vix_mean:.2f}")
    for etf in ETFS:
        d = panels[etf]
        print(f"{etf}: {len(d):,} days, {d.date.min():%Y-%m-%d} to {d.date.max():%Y-%m-%d}")

    print("\n== Step 1: raw yearly average |premium| (bp), selected years")
    t1 = step1_raw_trend(prem)
    print(t1.xs("avg_abs_bp", axis=1, level=1).loc[[1995, 2000, 2005, 2008, 2010, 2015, 2020, 2025]])

    print("\n== Step 2: stress effects (Poisson, year fixed effects)")
    coefs, base = step2_year_effects(panels, vix_mean)
    print(coefs[["days", "beta_VIX", "se_beta", "gamma_AbVol", "se_gamma",
                 "pct_per_VIX_point", "pct_if_volume_doubles"]].round(4))
    print("\nSPY: raw vs. baseline (bp), selected years")
    print(base["SPY"].loc[[2000, 2007, 2008, 2010, 2019, 2020], ["raw", "stress_multiplier", "delta", "baseline"]].round(2))

    print("\n== Step 3: era regression (OLS, bp; Newey-West SE in parentheses)")
    ols, pois = step3_era_regression(panels)
    print(ols)
    print("\nRobustness: era regression as Poisson (% change at each milestone)")
    print(pois)

    print(f"\nTables saved to {OUT}\nFigures saved to {FIG}")


if __name__ == "__main__":
    main()

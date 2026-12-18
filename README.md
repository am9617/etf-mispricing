# ETF Mispricing and Trading Technology
Here is the code for my project and how to use it. Below is a summary of findings. I also included the data from YCharts if you would like to replicate this!

## Main findings

- Average absolute premiums fell from 15 to 44 bp before 2001 to under 3.5 bp after 2009.
- After adjusting for the VIX and abnormal volume, most of the 2008 spike disappears. SPY 2008 goes from 23.5 bp raw to 12.6 bp adjusted. The large drop in 2009–2010 remains.
- In a Poisson era regression, the HFT-era dummy is associated with about 75% lower mispricing for SPY and DIA. QQQ improved mostly between 2001 and 2005.
- These are associations, not causal estimates. See the paper for limitations.

## Quick start

Requires Python 3.10 or newer.

```bash
git clone https://github.com/am9617/etf-mispricing.git
cd etf-mispricing
pip install -r requirements.txt
python Code/analysis.py
```

## Repository layout

```
Code/analysis.py        the full analysis, steps 1–3 (one script)
Data/
  premiums_daily.csv    date, SPY, DIA, QQQ: daily premium/discount to NAV, in %
  volume_daily.csv      date, SPY_volume, DIA_volume, QQQ_volume: daily share volume
  VIX_daily.csv         date, VIX: Cboe VIX daily close
Results/
  step1_raw_trend.csv               yearly average |premium| and % of days above 10 bp
  step2_stress_coefficients.csv     VIX and AbVol coefficients from the Poisson model
  step2_year_baselines.csv          raw, stress multiplier, delta and adjusted baseline by year
  step3_era_regression_ols.csv      era regression, OLS (basis points)
  step3_era_regression_poisson.csv  era regression, Poisson (% change)
  figures/step1_raw_trend.png
  figures/step2_raw_vs_adjusted.png
```

## Method

All standard errors are Newey–West (HAC) with 5 lags.

**Outcome.** The absolute premium in basis points, `|(Price − NAV) / NAV| × 10,000`.

**Stress controls.**
- `VIX`: the daily closing level.
- `AbVol = ln(volume today) − mean(ln volume over the previous 250 trading days)`. It requires at least 60 prior days and excludes today. 0 means a normal day, +0.69 means double the usual volume, and −0.69 means half.

**Step 1: raw trend.** The yearly average absolute premium, and the share of days above 10 bp.

**Step 2: stress-adjusted mispricing by year.** This step estimates a Poisson regression with year fixed effects, run once per ETF:

```
E[|Premium_t|] = exp( delta_year + beta * VIX_t + gamma * AbVol_t )
```

`beta` and `gamma` are shared across all years. Each year's adjusted baseline is that year's mispricing on a typical day (VIX at its sample mean of about 19.4, AbVol = 0):

```
Baseline_year = exp( delta_year + beta * 19.4 )
              = raw average_year / average stress multiplier_year
```

The script checks this identity with an `assert`.

**Step 3: era regression.** This step runs one regression per ETF with cumulative dummies:

```
|Premium_t| = a + b1*PostDecimal + b2*PostRegNMS + b3*HFTera + g1*VIX_t + g2*AbVol_t + e_t
```

| Dummy | Equals 1 from |
|---|---|
| PostDecimal | 2001-04-09 |
| PostRegNMS | 2007-07-09 |
| HFTera | 2009-01-01 |

Each coefficient is the step at its own milestone. It equals the difference between the stress-cleaned means of adjacent eras, which the script also checks with an `assert`. The same model is re-estimated as a Poisson regression as a robustness check, because OLS can predict negative values on calm days.

## Data sources

- Premiums/discounts to NAV and share volume: YCharts.
- VIX: Cboe Global Markets, daily close.

Sample starts: SPY 1993-01-29, DIA 1998-01-20, QQQ 1999-03-10. All end 2026-12-02.

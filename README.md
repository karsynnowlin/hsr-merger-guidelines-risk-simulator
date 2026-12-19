# HSR Second Request Risk Scorer & 2023 Merger Guidelines Simulator

**Author:** Karsyn Nowlin, Ph.D.  
**Domain:** Empirical Antitrust Economics · Horizontal Merger Control · Industrial Organization

## Overview

`hsr-merger-guidelines-risk-simulator` is a Python quantitative screening toolkit for evaluating horizontal transactions under U.S. federal merger control frameworks. It integrates market concentration thresholds from the **2010 Horizontal Merger Guidelines** and the tightened **2023 DOJ/FTC Merger Guidelines (Guideline 1)** with unilateral price-pressure diagnostics (**GUPPI**), calibrated **multinomial logit Bertrand-Nash post-merger price simulations**, and an illustrative logistic **Hart-Scott-Rodino (HSR) Second Request** risk index.

The codebase demonstrates how empirical antitrust practitioners combine structural market-share presumptions with differentiated-products demand calibration during preliminary merger review and agency advocacy.

---

## Methodological Framework

### 1. Structural Concentration & Guideline 1 Presumptions
Given pre-merger market shares $s_1, s_2, \dots, s_N$ (expressed on a $0\text{–}100$ percentage scale) for a proposed merger between firms $A$ and $B$:

$$\text{HHI}_{\text{pre}} = \sum_{i=1}^{N} s_i^2, \qquad \Delta\text{HHI} = 2 s_A s_B, \qquad \text{HHI}_{\text{post}} = \text{HHI}_{\text{pre}} + \Delta\text{HHI}$$

The pipeline flags structural presumptions across two historical enforcement regimes:
- **2010 Horizontal Merger Guidelines:** $\text{HHI}_{\text{post}} > 2{,}500$ and $\Delta\text{HHI} > 200$.
- **2023 DOJ/FTC Merger Guidelines (Guideline 1):**
  1. $\text{HHI}_{\text{post}} > 1{,}800$ and $\Delta\text{HHI} > 100$, **or**
  2. Combined post-merger share $(s_A + s_B) > 30\%$ and $\Delta\text{HHI} > 100$.

### 2. Logit Demand Calibration, GUPPI & Nash-Bertrand Equilibrium
Using observed pre-merger inside shares, prices $p_i$, Lerner margins $m_i = \frac{p_i - c_i}{p_i}$, and a configurable outside-good share $s_0$:
1. **Price Sensitivity ($\alpha$) & Mean Utilities ($\delta_i$):** Implies marginal costs $c_i = p_i(1 - m_i)$ and calibrates the price coefficient $\alpha$ from pre-merger single-product Bertrand first-order conditions, $p_i - c_i = \frac{1}{\alpha(1 - s_i)}$.
2. **Gross Upward Pricing Pressure Index (GUPPI):** Computes proportional diversion ratios $D_{A \to B} = \frac{s_B}{1 - s_A}$ and mutual GUPPIs:
   $$\text{GUPPI}_A = D_{A \to B} \cdot m_B \cdot \frac{p_B}{p_A}$$
3. **Unilateral Post-Merger Equilibrium:** Modifies the multi-product ownership matrix $\Omega$ so the merged entity jointly internalizes diversion between products $A$ and $B$, solving the system of non-linear first-order conditions via Powell's hybrid root solver (`scipy.optimize.root`):
   $$s(p) + \left(\Omega \odot \frac{\partial s(p)}{\partial p}\right)(p - c) = 0$$

### 3. HSR Second Request Logistic Risk Index
Combines $\text{HHI}_{\text{post}}$, $\Delta\text{HHI}$, $\max(\text{GUPPI}_A, \text{GUPPI}_B)$, Guideline 1 presumption triggers, maverick-competitor indicators, and sector enforcement priors into a bounded $[0, 1]$ probability score for comparative deal screening.

---

## Repository Structure

```text
hsr-merger-guidelines-risk-simulator/
├── merger_risk_pipeline.py                  # Core HHI, GUPPI, Bertrand solver & risk scoring script
├── requirements.txt                         # Python dependencies (numpy, pandas, scipy)
├── output/
│   └── hsr_second_request_screening.csv     # Generated multi-sector deal screening summary
└── README.md
```

---

## Installation & Replication

```bash
git clone [https://github.com/karsynnowlin/hsr-merger-guidelines-risk-simulator.git](https://github.com/karsynnowlin/hsr-merger-guidelines-risk-simulator.git)
cd hsr-merger-guidelines-risk-simulator
pip install -r requirements.txt
python merger_risk_pipeline.py
```

Running `merger_risk_pipeline.py` prints a comparative screening summary across three representative transactions (Enterprise Cloud SaaS, Specialty Outpatient Diagnostics, and Institutional Treasury Platforms) and writes the full output table to `output/hsr_second_request_screening.csv`.

### Output Schema (`output/hsr_second_request_screening.csv`)
| Column | Description |
| :--- | :--- |
| `Deal_ID`, `Sector` | Transaction identifier and industry vertical |
| `Pre_HHI`, `Post_HHI`, `Delta_HHI` | Market concentration metrics ($0\text{–}10{,}000$ scale) |
| `Combined_Share_Pct` | Merged entity inside market share ($\%$) |
| `Presumption_2010_HMG` | Boolean trigger under 2010 Horizontal Merger Guidelines |
| `Presumption_2023_Guidelines` | Boolean trigger under 2023 Merger Guidelines (Guideline 1) |
| `Diversion_A_to_B_Pct` | Calibrated logit diversion ratio from Acquirer to Target ($\%$) |
| `GUPPI_Acquirer_Pct`, `GUPPI_Target_Pct` | Gross Upward Pricing Pressure Indices ($\%$) |
| `PostMerger_PriceChange_*_Pct` | Simulated unilateral Nash-Bertrand price change ($\%$) |
| `MarketWide_Weighted_PriceEffect_Pct` | Share-weighted industry price change ($\%$) |
| `Second_Request_Prob` | Illustrative calibrated probability of HSR Second Request review |

---

## Disclaimer
All transaction scenarios, market shares, margins, and risk-index weights in this repository are synthetic/illustrative constructs for academic and methodological demonstration. Nothing herein constitutes legal advice or confidential client data.

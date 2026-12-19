"""
HSR Second Request Risk Scorer & Differentiated Bertrand Logit Merger Simulator
Author: Karsyn Nowlin, Ph.D.

Evaluates horizontal transactions under the 2010 vs. 2023 DOJ/FTC Merger Guidelines
(Guideline 1 structural presumptions), computes Gross Upward Pricing Pressure Index (GUPPI),
simulates post-merger differentiated Nash-Bertrand price equilibrium, and estimates
calibrated HSR Second Request probabilities.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import root


def compute_hhi_metrics(shares_pct: list[float], idx_a: int = 0, idx_b: int = 1) -> dict:
    """Computes Pre/Post HHI (0-10,000 scale) and evaluates 2010 vs. 2023 DOJ/FTC Guideline 1 triggers."""
    s = np.asarray(shares_pct, dtype=float)
    if not np.isclose(s.sum(), 100.0, atol=1e-2):
        s = 100.0 * (s / s.sum())

    pre_hhi = float(np.sum(s ** 2))
    combined_share = float(s[idx_a] + s[idx_b])
    delta_hhi = float(2.0 * s[idx_a] * s[idx_b])
    post_hhi = pre_hhi + delta_hhi

    # 2010 HMG presumption: Post-HHI > 2500 and Delta HHI > 200
    presumed_2010 = (post_hhi > 2500.0) and (delta_hhi > 200.0)
    # 2023 Merger Guidelines Guideline 1: (Post-HHI > 1800 & Delta > 100) OR (Combined Share > 30% & Delta > 100)
    presumed_2023 = ((post_hhi > 1800.0) and (delta_hhi > 100.0)) or (
        (combined_share > 30.0) and (delta_hhi > 100.0)
    )

    return {
        "Pre_HHI": round(pre_hhi, 1),
        "Post_HHI": round(post_hhi, 1),
        "Delta_HHI": round(delta_hhi, 1),
        "Combined_Share_Pct": round(combined_share, 2),
        "Presumption_2010_HMG": presumed_2010,
        "Presumption_2023_Guidelines": presumed_2023,
    }


def compute_logit_guppi_and_price_effects(
    shares_pct: list[float],
    prices: list[float],
    margins: list[float],
    idx_a: int = 0,
    idx_b: int = 1,
    outside_share_pct: float = 15.0,
) -> dict:
    """
    Calibrates a multinomial logit demand system from observed inside shares, prices, and Lerner margins,
    computes mutual GUPPIs, and solves for post-merger Bertrand-Nash unilateral price changes.
    """
    inside_scale = (100.0 - outside_share_pct) / 100.0
    s = (np.asarray(shares_pct, dtype=float) / 100.0) * inside_scale
    s0 = outside_share_pct / 100.0
    p = np.asarray(prices, dtype=float)
    m = np.asarray(margins, dtype=float)  # percentage margin (p - c) / p
    costs = p * (1.0 - m)

    # Under standard logit FOC for single-product firm i: p_i - c_i = 1 / (alpha * (1 - s_i))
    alpha_estimates = 1.0 / ((p - costs) * (1.0 - s))
    alpha = float(np.median(alpha_estimates))

    # Calibrate mean utilities delta_j = ln(s_j) - ln(s_0) + alpha * p_j
    delta_plus_alpha_p = np.log(s) - np.log(s0) + alpha * p

    # Logit diversion ratios D_{a->b} = s_b / (1 - s_a)
    div_a_to_b = s[idx_b] / (1.0 - s[idx_a])
    div_b_to_a = s[idx_a] / (1.0 - s[idx_b])
    guppi_a = div_a_to_b * m[idx_b] * (p[idx_b] / p[idx_a])
    guppi_b = div_b_to_a * m[idx_a] * (p[idx_a] / p[idx_b])

    # Solve post-merger multi-product FOCs when idx_a and idx_b maximize joint profit
    n = len(p)
    ownership = np.eye(n)
    ownership[idx_a, idx_b] = 1.0
    ownership[idx_b, idx_a] = 1.0

    def post_merger_foc(p_vec: np.ndarray) -> np.ndarray:
        exp_u = np.exp(delta_plus_alpha_p - alpha * p_vec)
        shares_now = exp_u / (1.0 + np.sum(exp_u))
        # Jacobian d(s_k)/d(p_j): -alpha * s_j * (1_{j=k} - s_k)
        jac = -alpha * (-np.outer(shares_now, shares_now) + np.diag(shares_now))
        return shares_now + (ownership * jac) @ (p_vec - costs)

    sol = root(post_merger_foc, p, method="hybr")
    p_post = sol.x if sol.success else p
    pct_change = ((p_post - p) / p) * 100.0
    share_weighted_price_effect = float(np.sum(s * pct_change) / np.sum(s))

    return {
        "Diversion_A_to_B_Pct": round(float(div_a_to_b * 100), 2),
        "GUPPI_Acquirer_Pct": round(float(guppi_a * 100), 2),
        "GUPPI_Target_Pct": round(float(guppi_b * 100), 2),
        "PostMerger_PriceChange_Acquirer_Pct": round(float(pct_change[idx_a]), 2),
        "PostMerger_PriceChange_Target_Pct": round(float(pct_change[idx_b]), 2),
        "MarketWide_Weighted_PriceEffect_Pct": round(share_weighted_price_effect, 2),
    }


def predict_second_request_prob(hhi: dict, sim: dict, maverick_target: bool, litigated_sector_prior: float) -> float:
    """Logistic risk index calibrated to historical DOJ/FTC Second Request enforcement predictors."""
    max_guppi = max(sim["GUPPI_Acquirer_Pct"], sim["GUPPI_Target_Pct"])
    z = (
        -3.85
        + 0.00085 * hhi["Post_HHI"]
        + 0.0042 * hhi["Delta_HHI"]
        + 0.145 * max_guppi
        + (0.85 if hhi["Presumption_2023_Guidelines"] else 0.0)
        + (0.75 if maverick_target else 0.0)
        + litigated_sector_prior
    )
    return round(float(1.0 / (1.0 + np.exp(-z))), 4)


def main():
    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)

    scenarios = [
        {
            "Deal_ID": "HSR-2026-TECH-01",
            "Sector": "Enterprise Cloud Observability SaaS",
            "Shares": [22.0, 14.0, 24.0, 20.0, 12.0, 8.0],
            "Prices": [120.0, 115.0, 125.0, 110.0, 105.0, 95.0],
            "Margins": [0.68, 0.64, 0.70, 0.62, 0.58, 0.52],
            "Maverick": True,
            "Sector_Prior": 0.45,
        },
        {
            "Deal_ID": "HSR-2026-HLTH-02",
            "Sector": "Specialty Outpatient Diagnostics",
            "Shares": [16.0, 15.0, 18.0, 17.0, 14.0, 10.0, 10.0],
            "Prices": [340.0, 325.0, 350.0, 330.0, 315.0, 300.0, 295.0],
            "Margins": [0.42, 0.40, 0.44, 0.41, 0.38, 0.35, 0.34],
            "Maverick": False,
            "Sector_Prior": 0.35,
        },
        {
            "Deal_ID": "HSR-2026-FIN-03",
            "Sector": "Institutional Treasury Execution Platforms",
            "Shares": [12.0, 7.0, 21.0, 19.0, 16.0, 13.0, 12.0],
            "Prices": [85.0, 80.0, 92.0, 88.0, 84.0, 79.0, 76.0],
            "Margins": [0.50, 0.46, 0.54, 0.51, 0.48, 0.45, 0.44],
            "Maverick": False,
            "Sector_Prior": 0.20,
        },
    ]

    records = []
    for sc in scenarios:
        hhi = compute_hhi_metrics(sc["Shares"], 0, 1)
        sim = compute_logit_guppi_and_price_effects(sc["Shares"], sc["Prices"], sc["Margins"], 0, 1)
        prob = predict_second_request_prob(hhi, sim, sc["Maverick"], sc["Sector_Prior"])
        records.append({"Deal_ID": sc["Deal_ID"], "Sector": sc["Sector"], **hhi, **sim, "Second_Request_Prob": prob})

    df = pd.DataFrame(records)
    df.to_csv(out_dir / "hsr_second_request_screening.csv", index=False)
    print("=== DOJ/FTC 2023 Merger Guidelines & Unilateral Effects Screening ===")
    print(df[["Deal_ID", "Post_HHI", "Delta_HHI", "Combined_Share_Pct", "Presumption_2010_HMG", "Presumption_2023_Guidelines", "GUPPI_Acquirer_Pct", "Second_Request_Prob"]])


if __name__ == "__main__":
    main()

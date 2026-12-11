"""
================================================================================
AMEX CREDIT RISK COMPETITION - REGULATORY COMPLIANCE TEST SUITE
Run after the Phase 1 notebook. Requires: master, active, safe_export, EXPORT_DIR
================================================================================

WHAT THIS TESTS
    C1  Prohibited-variable audit      Does the control use any ECOA prohibited basis?
    C2  Elderly protection test        Reg B: 62+ treated at least as favorably?
    C3  Proxy leakage test             Can protected status be inferred from the inputs?
    C4  Adverse impact ratios          Four-fifths screen across groups
    C5  Performance consistency         Does the control work equally well everywhere?
    C6  Ability-to-pay coverage         Reg Z inputs present; under-21 population
    C7  Transparency / reason codes     Can every flag be explained in one sentence?

LEGAL BASIS (verify citations with counsel before quoting in a deliverable)
    ECOA / Reg B, 12 CFR 1002.2(z)  prohibited bases
    ECOA / Reg B, 12 CFR 1002.2(p)  age permitted only in an empirically derived,
                                    demonstrably and statistically sound system;
                                    besides age, no other prohibited basis may be
                                    used as a variable; 62+ not assigned a negative
                                    factor or value (1002.2(o) defines elderly)
    TILA / Reg Z, 12 CFR 1026.51(a) ability to pay must be considered when a card
                                    issuer increases a credit limit, whether the
                                    increase is consumer-requested or issuer-initiated
    TILA / Reg Z, 12 CFR 1026.51(b)(2) credit line increases for consumers under 21

NOTE ON DISPARATE IMPACT
    Executive Order 14281 (April 2025) directed agencies to stop using disparate
    impact liability. The CFPB ceased using it in supervision and enforcement, and
    a final Regulation B rule removing the effects-test language took effect
    July 21, 2026. Tests C3-C5 are therefore run as PRUDENT INTERNAL CONTROLS,
    not as a federal compliance requirement. State fair lending statutes and the
    Fair Housing Act are unaffected by the federal change.
================================================================================
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import HistGradientBoostingClassifier

RANDOM_STATE = 42
ELDERLY_AGE = 62          # Reg B 1002.2(o)
YOUNG_CONSUMER_AGE = 21   # Reg Z 1026.51(b)(2)
FOUR_FIFTHS = 0.80


# =============================================================================
# === CELL C1 === PROHIBITED-VARIABLE AUDIT
# =============================================================================
# Classify every field in the dataset against ECOA prohibited bases.
FIELD_STATUS = {
    "CODE_GENDER":          ("PROHIBITED", "Sex - 1002.2(z). Never a model variable."),
    "NAME_FAMILY_STATUS":   ("PROHIBITED", "Marital status - 1002.2(z). Never a model variable."),
    "DAYS_BIRTH":           ("RESTRICTED", "Age - permitted only in an empirically derived, "
                                           "demonstrably and statistically sound system, "
                                           "and 62+ may not be assigned a negative value."),
    "AGE_YEARS":            ("RESTRICTED", "Same as DAYS_BIRTH."),
    "AGE_BAND":             ("RESTRICTED", "Same as DAYS_BIRTH."),
    "NAME_INCOME_TYPE":     ("PROXY RISK", "'Pensioner' is an age proxy. Do not use as a "
                                           "model variable; descriptive reporting only."),
    "OCCUPATION_TYPE":      ("PROXY RISK", "Missingness is ~99.8% pensioners, so a "
                                           "'not disclosed' indicator is an age proxy."),
    "CNT_CHILDREN":         ("PROXY RISK", "Historically linked to sex and marital status "
                                           "discrimination. Avoid as a model variable."),
    "CNT_FAM_MEMBERS":      ("PROXY RISK", "Same as CNT_CHILDREN."),
    "AMT_INCOME_TOTAL":     ("REQUIRED",   "Reg Z 1026.51(a) ability-to-pay input. "
                                           "Low predictive value does not permit removal."),
    "DAYS_EMPLOYED":        ("PERMITTED",  "Employment history. Not a prohibited basis."),
    "FLAG_OWN_CAR":         ("PERMITTED",  "Asset ownership."),
    "FLAG_OWN_REALTY":      ("PERMITTED",  "Asset ownership."),
    "NAME_EDUCATION_TYPE":  ("PERMITTED",  "Not a prohibited basis federally. Some state "
                                           "laws and reputational considerations apply."),
    "NAME_HOUSING_TYPE":    ("PERMITTED",  "Not a prohibited basis."),
    "early_30plus":         ("PERMITTED",  "Own payment record. Not a prohibited basis."),
    "early_mild":           ("PERMITTED",  "Own payment record."),
    "early_active":         ("PERMITTED",  "Own usage record."),
}

# The RECOMMENDED CONTROL uses only these inputs:
CONTROL_INPUTS = ["early_30plus"]

audit = pd.DataFrame(
    [{"field": k, "status": v[0], "basis": v[1],
      "used_in_recommended_control": k in CONTROL_INPUTS}
     for k, v in FIELD_STATUS.items()]
).sort_values(["used_in_recommended_control", "status"], ascending=[False, True])

violations = audit[(audit["used_in_recommended_control"]) &
                   (audit["status"].isin(["PROHIBITED", "RESTRICTED", "PROXY RISK"]))]
print(f"C1 PROHIBITED-VARIABLE AUDIT: {len(violations)} issue(s) in the control inputs")
assert len(violations) == 0, f"Control uses a restricted field: {list(violations['field'])}"
display(safe_export(audit, "C1_prohibited_variable_audit"))


# =============================================================================
# === CELL C2 === ELDERLY PROTECTION TEST (Reg B 1002.2(p))
# =============================================================================
# Requirement: applicants 62 or older must be treated AT LEAST AS FAVORABLY as
# applicants under 62. Favorable outcome here = NOT flagged for review.
comp = active.merge(
    master[["ID", "AGE_YEARS", "AGE_BAND", "CODE_GENDER", "NAME_INCOME_TYPE",
            "AMT_INCOME_TOTAL", "NAME_FAMILY_STATUS"]], on="ID", how="left")
comp["FLAGGED"] = (comp["early_30plus"] > 0).astype(int)
comp["ELDERLY"] = (comp["AGE_YEARS"] >= ELDERLY_AGE).astype(int)

eld = (comp.groupby("ELDERLY")
           .agg(n_clients=("ID", "nunique"),
                flag_rate=("FLAGGED", "mean"),
                later_severe_rate=("later_severe", "mean"))
           .reset_index().round(4))
eld["group"] = np.where(eld["ELDERLY"] == 1, f"{ELDERLY_AGE}+", f"Under {ELDERLY_AGE}")

if len(eld) == 2:
    rate_elderly = float(eld.loc[eld["ELDERLY"] == 1, "flag_rate"].iloc[0])
    rate_younger = float(eld.loc[eld["ELDERLY"] == 0, "flag_rate"].iloc[0])
    # Favorable = not flagged. Elderly must not be flagged at a higher rate.
    passes = rate_elderly <= rate_younger
    chi2, p, _, _ = stats.chi2_contingency(
        pd.crosstab(comp["ELDERLY"], comp["FLAGGED"]))
    print(f"C2 ELDERLY TEST: {ELDERLY_AGE}+ flag rate {rate_elderly:.4f} vs "
          f"under-{ELDERLY_AGE} {rate_younger:.4f} | p={p:.4f} | "
          f"{'PASS' if passes else 'REVIEW'}")
    eld["reg_b_elderly_test"] = "PASS" if passes else "REVIEW - elderly flagged more often"
    eld["chi2_p_value"] = round(p, 4)

display(safe_export(eld.drop(columns="ELDERLY"), "C2_elderly_protection_test",
                    count_col="n_clients"))


# =============================================================================
# === CELL C3 === PROXY LEAKAGE TEST
# =============================================================================
# Question: can a protected attribute be predicted from the control's inputs?
# AUC near 0.50 means the inputs carry no information about that attribute.
def proxy_auc(X, y, label):
    y = pd.Series(y).astype(int)
    if y.nunique() < 2 or y.sum() < 30:
        return {"protected_attribute": label, "n": len(y), "auc": np.nan,
                "interpretation": "too few cases to test"}
    clf = HistGradientBoostingClassifier(max_depth=3, max_iter=150,
                                         random_state=RANDOM_STATE)
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    auc = cross_val_score(clf, X, y, cv=cv, scoring="roc_auc").mean()
    interp = ("no proxy signal" if auc < 0.55 else
              "weak proxy signal - monitor" if auc < 0.60 else
              "PROXY RISK - inputs encode this attribute")
    return {"protected_attribute": label, "n": len(y),
            "auc": round(float(auc), 4), "interpretation": interp}


Xc = comp[["early_30plus", "early_mild", "early_active"]].fillna(0)
proxy = pd.DataFrame([
    proxy_auc(Xc, (comp["CODE_GENDER"].astype(str).str.upper() == "M"), "Sex (male)"),
    proxy_auc(Xc, comp["ELDERLY"], f"Age {ELDERLY_AGE}+"),
    proxy_auc(Xc, (comp["NAME_FAMILY_STATUS"].astype(str) == "Married"), "Marital status (married)"),
    proxy_auc(Xc, (comp["NAME_INCOME_TYPE"].astype(str) == "Pensioner"), "Pensioner (age proxy)"),
])
print("\nC3 PROXY LEAKAGE TEST")
display(safe_export(proxy, "C3_proxy_leakage_test"))


# =============================================================================
# === CELL C4 === ADVERSE IMPACT RATIOS (four-fifths screen)
# =============================================================================
# AIR = group's favorable-outcome rate / most-favored group's rate.
# Below 0.80 is the conventional flag. Prudent control, not a federal requirement.
def adverse_impact(df, dim, outcome="FLAGGED", min_n=30):
    g = (df.groupby(dim)
           .agg(n_clients=("ID", "nunique"), flag_rate=(outcome, "mean"))
           .reset_index())
    g = g[g["n_clients"] >= min_n].copy()
    if g.empty:
        return g
    g["favorable_rate"] = 1 - g["flag_rate"]
    best = g["favorable_rate"].max()
    g["adverse_impact_ratio"] = (g["favorable_rate"] / best).round(4)
    g["four_fifths_screen"] = np.where(
        g["adverse_impact_ratio"] >= FOUR_FIFTHS, "PASS", "REVIEW")
    g.insert(0, "dimension", dim)
    g = g.rename(columns={dim: "group"})
    return g.round(4)


air = pd.concat([adverse_impact(comp, d) for d in
                 ["CODE_GENDER", "AGE_BAND", "NAME_INCOME_TYPE", "NAME_FAMILY_STATUS"]],
                ignore_index=True)
print("\nC4 ADVERSE IMPACT RATIOS")
print(f"   groups below the four-fifths threshold: "
      f"{int((air['four_fifths_screen'] == 'REVIEW').sum())}")
display(safe_export(air, "C4_adverse_impact_ratios", count_col="n_clients"))


# =============================================================================
# === CELL C5 === PERFORMANCE CONSISTENCY
# =============================================================================
# A control that works in one group and not another is a design defect even where
# disparate impact is not federally enforced.
def consistency(df, dim, min_n=100):
    rows = []
    for level, g in df.groupby(dim):
        if g["ID"].nunique() < min_n or g["later_severe"].sum() < 5:
            continue
        f = g[g["FLAGGED"] == 1]["later_severe"]
        u = g[g["FLAGGED"] == 0]["later_severe"]
        if len(f) < 20 or len(u) < 20 or u.mean() == 0:
            continue
        rows.append({"dimension": dim, "group": str(level),
                     "n_clients": int(g["ID"].nunique()),
                     "flagged_severe_rate": round(float(f.mean()), 4),
                     "unflagged_severe_rate": round(float(u.mean()), 4),
                     "lift": round(float(f.mean() / u.mean()), 2)})
    return pd.DataFrame(rows)


cons = pd.concat([consistency(comp, d) for d in
                  ["CODE_GENDER", "AGE_BAND", "NAME_INCOME_TYPE"]], ignore_index=True)
if not cons.empty:
    spread = cons["lift"].max() / cons["lift"].min()
    print(f"\nC5 PERFORMANCE CONSISTENCY: lift ranges {cons['lift'].min():.1f}x to "
          f"{cons['lift'].max():.1f}x (spread {spread:.1f}x)")
display(safe_export(cons, "C5_performance_consistency", count_col="n_clients"))


# =============================================================================
# === CELL C6 === ABILITY-TO-PAY COVERAGE (Reg Z 1026.51)
# =============================================================================
# Reg Z requires ability to pay to be considered on ANY credit limit increase.
# The behavioral control is a SCREEN ON TOP OF that assessment, not a substitute.
atp = pd.DataFrame([{
    "check": "clients missing income (Reg Z ability-to-pay input)",
    "n": int(comp["AMT_INCOME_TOTAL"].isna().sum()),
    "note": "Income must be retained in the process regardless of predictive value.",
}, {
    "check": f"clients under {YOUNG_CONSUMER_AGE} (Reg Z 1026.51(b)(2))",
    "n": int((comp["AGE_YEARS"] < YOUNG_CONSUMER_AGE).sum()),
    "note": "Independent ability to pay required before any limit increase.",
}, {
    "check": "youngest client in portfolio (years)",
    "n": round(float(comp["AGE_YEARS"].min()), 1),
    "note": "Confirms whether the under-21 rule is in scope at all.",
}, {
    "check": "flagged accounts proposed for line-increase exclusion",
    "n": int(comp["FLAGGED"].sum()),
    "note": "Exclusion from an increase is not itself a Reg Z ability-to-pay decision.",
}])
print("\nC6 ABILITY-TO-PAY COVERAGE")
display(safe_export(atp, "C6_ability_to_pay_coverage"))


# =============================================================================
# === CELL C7 === TRANSPARENCY / REASON-CODE TEST
# =============================================================================
# Every flagged account must have a plain-language reason. A control that cannot
# produce one creates adverse-action notice problems if it drives a decline.
tiers = (comp[comp["FLAGGED"] == 1]
         .assign(tier=pd.cut(comp.loc[comp["FLAGGED"] == 1, "early_30plus"],
                             [0, 1, 2, 99],
                             labels=["Tier 1", "Tier 2", "Tier 3"]))
         .groupby("tier")
         .agg(n_clients=("ID", "nunique"),
              later_severe_rate=("later_severe", "mean"))
         .reset_index().round(4))
tiers["reason_statement"] = [
    "One payment 30 or more days past due in the first six months",
    "Two payments 30 or more days past due in the first six months",
    "Three or more payments 30 or more days past due in the first six months",
][:len(tiers)]
print("\nC7 REASON CODES")
display(safe_export(tiers, "C7_reason_codes", count_col="n_clients"))

print("\n" + "=" * 70)
print("COMPLIANCE SUITE COMPLETE. Exports C1-C7 written to", EXPORT_DIR)
print("=" * 70)

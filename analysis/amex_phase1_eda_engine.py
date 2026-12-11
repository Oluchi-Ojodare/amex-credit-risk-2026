"""
================================================================================
AMEX CREDIT RISK BUSINESS ANALYTICS COMPETITION - FALL 2026
PHASES 1-2: INTEGRITY, FEATURE ENGINEERING, TESTING, MODELLING, POLICY GROUPS
University of Arizona | HSLopez School of Business Analytics
================================================================================

PURPOSE
    Runs end-to-end locally in Google Colab. Every output written to disk is an
    AGGREGATE table (group-level counts, rates, test statistics). No client IDs
    and no client-level rows are ever exported.

PRIVACY CONTRACT
    - safe_export() strips any ID-like column and suppresses any group with
      fewer than MIN_CELL_SIZE clients before writing to /content/exports.
    - Only files in /content/exports are cleared for sharing outside the team.

HOW TO USE IN COLAB
    Each block marked `# === CELL n ===` can be pasted into its own cell, or run
    the whole file with %run. Sections are independent after CELL 3.

STRUCTURE
    CELL 0  Setup, config, privacy guard
    CELL 1  Load + schema normalization
    CELL 2  Data integrity and anomaly audit
    CELL 3  Credit-record behavioral feature engineering + label reconstruction
    CELL 4  Label reconciliation against Worksheet 2 (judge-defense check)
    CELL 5  Application-record feature engineering
    CELL 6  Univariate profiling by risk class
    CELL 7  Categorical tests: chi-square, Cramer's V, adjusted residuals
    CELL 8  Continuous tests: Mann-Whitney, rank-biserial, KS, decile tables
    CELL 9  Weight of Evidence / Information Value
    CELL 10 Multivariate: logistic regression (odds ratios), VIF
    CELL 11 Tree ensemble, permutation importance, gains/lift, KS statistic
    CELL 12 Interpretable segment rules (shallow decision tree)
    CELL 13 Observation-window sensitivity + dormant-exclusion sensitivity
    CELL 14 Tableau extract builder (client-level, stays local)
    CELL 15 Early-warning window: months 1-6 versus months 7+
    CELL 16 Corrected early-warning test (30+ days) + mild-lateness null
    CELL 17 Review volumes + flag consistency across demographics
    CELL 18 Three-model comparison: application vs behaviour vs combined
    CELL 19 Fair comparison, combined-model drivers, iv vs actual default
    CELL 20 Early trajectory slope + usage continuum
    CELL 21 Tier by direction
    CELL 22 Refined policy capture
    CELL 23 Policy groups + tableau extract v3
================================================================================
"""

# =============================================================================
# === CELL 0 === SETUP, CONFIG, PRIVACY GUARD
# =============================================================================
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 60)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

# ---- CONFIG ------------------------------------------------------------------
DATA_FOLDER = Path(
    "/content/drive/MyDrive/Colab Notebooks/Final Case"
)

APPLICATION_WORKBOOK = DATA_FOLDER / "Client_Credit_Characteristics.xlsx"
RISK_WORKBOOK = DATA_FOLDER / "Client_Risk_Status_Determination.xlsx"

# Tab names inside each workbook. Cell 1 prints the real tab names on load,
# so correct these here if the printout differs.
SHEET_APPLICATION = "application_record"   # in APPLICATION_WORKBOOK
SHEET_CREDIT = "credit_record"             # in APPLICATION_WORKBOOK
SHEET_RISK = 0                             # first tab of RISK_WORKBOOK

EXPORT_DIR = Path("/content/exports")      # shareable aggregates only
LOCAL_DIR = Path("/content/local_only")    # client-level, never leaves Colab
MIN_CELL_SIZE = 10                         # suppression threshold
RANDOM_STATE = 42

EXPORT_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_DIR.mkdir(parents=True, exist_ok=True)

ID_LIKE = {"ID", "Id", "id", "CLIENT_ID", "client_id"}


def safe_export(df, name, count_col=None, note=""):
    """
    Write an aggregate table cleared for external sharing.

    - Drops any identifier column.
    - Suppresses rows whose client count is below MIN_CELL_SIZE.
    """
    out = df.copy()
    dropped = [c for c in out.columns if c in ID_LIKE]
    out = out.drop(columns=dropped, errors="ignore")

    suppressed = 0
    if count_col and count_col in out.columns:
        mask = out[count_col] < MIN_CELL_SIZE
        suppressed = int(mask.sum())
        out = out.loc[~mask]

    out.to_csv(EXPORT_DIR / f"{name}.csv", index=False)
    print(f"[EXPORT] {name}.csv | rows={len(out)} | suppressed={suppressed}"
          f"{' | dropped=' + str(dropped) if dropped else ''}")
    if note:
        print(f"         note: {note}")
    return out


def local_save(df, name):
    """Client-level artifact. Stays in Colab, never shared."""
    df.to_parquet(LOCAL_DIR / f"{name}.parquet", index=False)
    print(f"[LOCAL ONLY] {name}.parquet | rows={len(df):,}")


# =============================================================================
# === CELL 1 === LOAD + SCHEMA NORMALIZATION
# =============================================================================
def normalize_columns(df):
    """Workbook headers frequently carry trailing spaces and mixed case."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def resolve_sheet(path, wanted):
    """Match a tab name case- and whitespace-insensitively, or take it by index."""
    available = pd.ExcelFile(path).sheet_names
    if isinstance(wanted, int):
        return available[wanted]
    lookup = {str(s).strip().lower(): s for s in available}
    key = str(wanted).strip().lower()
    if key in lookup:
        return lookup[key]
    raise KeyError(
        f"Tab '{wanted}' not found in {path.name}. Available tabs: {available}"
    )


# ---- Locate the workbooks and show what is inside them ------------------------
for wb in (APPLICATION_WORKBOOK, RISK_WORKBOOK):
    if not wb.exists():
        raise FileNotFoundError(
            f"Not found: {wb}\nCheck DATA_FOLDER in Cell 0 and that Drive is mounted. "
            f"Folder contents: {sorted(p.name for p in DATA_FOLDER.glob('*')) if DATA_FOLDER.exists() else 'folder missing'}"
        )
    print(f"{wb.name}: {pd.ExcelFile(wb).sheet_names}")

# ---- Load (the data-dictionary tab is documentation only and is not read) -----
app = normalize_columns(pd.read_excel(
    APPLICATION_WORKBOOK, sheet_name=resolve_sheet(APPLICATION_WORKBOOK, SHEET_APPLICATION)))
crd = normalize_columns(pd.read_excel(
    APPLICATION_WORKBOOK, sheet_name=resolve_sheet(APPLICATION_WORKBOOK, SHEET_CREDIT)))
risk = normalize_columns(pd.read_excel(
    RISK_WORKBOOK, sheet_name=resolve_sheet(RISK_WORKBOOK, SHEET_RISK)))

# Worksheet 2 header map (adjust right-hand side only if your tab differs)
RISK_COLS = {
    "Client Status": "COMMITTEE_STATUS",
    "Auto High Risk": "COMMITTEE_AUTO_HIGH",
    "Auto Low Risk": "COMMITTEE_AUTO_LOW",
    "Score": "COMMITTEE_SCORE",
    "Number of Months Observed": "COMMITTEE_MONTHS_OBS",
    "Severe Delinquency Months": "COMMITTEE_SEVERE_MONTHS",
    "Has Severe Delinquency": "COMMITTEE_HAS_SEVERE",
}
risk = risk.rename(columns=RISK_COLS)

crd["STATUS"] = crd["STATUS"].astype(str).str.strip().str.upper()

print(f"\napplication_record : {app.shape[0]:,} rows x {app.shape[1]} cols")
print(f"credit_record      : {crd.shape[0]:,} rows x {crd.shape[1]} cols")
print(f"risk_determination : {risk.shape[0]:,} rows x {risk.shape[1]} cols")


# === CELL 1 === LOAD + SCHEMA NORMALIZATION
# =============================================================================
def normalize_columns(df):
    """Workbook headers frequently carry trailing spaces and mixed case."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


app = normalize_columns(pd.read_excel(WORKBOOK_PATH, sheet_name=SHEET_APPLICATION))
crd = normalize_columns(pd.read_excel(WORKBOOK_PATH, sheet_name=SHEET_CREDIT))
risk = normalize_columns(pd.read_excel(WORKBOOK_PATH, sheet_name=SHEET_RISK))

# Worksheet 2 header map (adjust right-hand side only if your tab differs)
RISK_COLS = {
    "Client Status": "COMMITTEE_STATUS",
    "Auto High Risk": "COMMITTEE_AUTO_HIGH",
    "Auto Low Risk": "COMMITTEE_AUTO_LOW",
    "Score": "COMMITTEE_SCORE",
    "Number of Months Observed": "COMMITTEE_MONTHS_OBS",
    "Severe Delinquency Months": "COMMITTEE_SEVERE_MONTHS",
    "Has Severe Delinquency": "COMMITTEE_HAS_SEVERE",
}
risk = risk.rename(columns=RISK_COLS)

crd["STATUS"] = crd["STATUS"].astype(str).str.strip().str.upper()

print(f"application_record : {app.shape[0]:,} rows x {app.shape[1]} cols")
print(f"credit_record      : {crd.shape[0]:,} rows x {crd.shape[1]} cols")
print(f"risk_determination : {risk.shape[0]:,} rows x {risk.shape[1]} cols")


# =============================================================================
# === CELL 2 === DATA INTEGRITY AND ANOMALY AUDIT
# =============================================================================
APP_CATEGORICAL = [
    "CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE",
]
APP_NUMERIC = [
    "CNT_CHILDREN", "AMT_INCOME_TOTAL", "DAYS_BIRTH", "DAYS_EMPLOYED",
    "CNT_FAM_MEMBERS",
]
APP_FLAGS = ["FLAG_MOBIL", "FLAG_WORK_PHONE", "FLAG_PHONE", "FLAG_EMAIL"]

DAYS_EMPLOYED_PLACEHOLDER = 365243  # sentinel for "not currently employed"


def column_profile(df, label):
    rows = []
    for c in df.columns:
        s = df[c]
        rows.append({
            "table": label,
            "column": c,
            "dtype": str(s.dtype),
            "n_missing": int(s.isna().sum()),
            "pct_missing": round(100 * s.isna().mean(), 2),
            "n_distinct": int(s.nunique(dropna=True)),
            "zero_variance": bool(s.nunique(dropna=True) <= 1),
        })
    return pd.DataFrame(rows)


profile = pd.concat([
    column_profile(app, "application_record"),
    column_profile(crd, "credit_record"),
    column_profile(risk, "risk_determination"),
], ignore_index=True)
safe_export(profile, "01_column_profile")

# --- Join and key integrity ---------------------------------------------------
app_ids, crd_ids, risk_ids = set(app["ID"]), set(crd["ID"]), set(risk["ID"])
integrity = pd.DataFrame([
    {"check": "application rows", "value": len(app)},
    {"check": "application unique IDs", "value": app["ID"].nunique()},
    {"check": "duplicate application IDs", "value": int(app["ID"].duplicated().sum())},
    {"check": "credit_record rows", "value": len(crd)},
    {"check": "credit_record unique IDs", "value": crd["ID"].nunique()},
    {"check": "IDs in application only", "value": len(app_ids - crd_ids)},
    {"check": "IDs in credit only", "value": len(crd_ids - app_ids)},
    {"check": "IDs in both", "value": len(app_ids & crd_ids)},
    {"check": "IDs in risk sheet not in application", "value": len(risk_ids - app_ids)},
])
safe_export(integrity, "02_join_integrity")

# --- Duplicate applicants (identical attribute vector, different ID) ----------
dupe_key = [c for c in APP_CATEGORICAL + APP_NUMERIC + APP_FLAGS if c in app.columns]
dupe_groups = app.duplicated(subset=dupe_key, keep=False)
safe_export(pd.DataFrame([{
    "check": "rows sharing an identical attribute vector",
    "n_rows": int(dupe_groups.sum()),
    "pct_of_applications": round(100 * dupe_groups.mean(), 2),
    "n_distinct_vectors": int(app.loc[dupe_groups, dupe_key].drop_duplicates().shape[0]),
}]), "03_duplicate_applicant_check")

# --- Anomaly flags ------------------------------------------------------------
anomalies = pd.DataFrame([
    {"anomaly": "DAYS_EMPLOYED == 365243 (sentinel)",
     "n": int((app["DAYS_EMPLOYED"] == DAYS_EMPLOYED_PLACEHOLDER).sum()),
     "pct": round(100 * (app["DAYS_EMPLOYED"] == DAYS_EMPLOYED_PLACEHOLDER).mean(), 2)},
    {"anomaly": "DAYS_EMPLOYED > 0 (any positive)",
     "n": int((app["DAYS_EMPLOYED"] > 0).sum()),
     "pct": round(100 * (app["DAYS_EMPLOYED"] > 0).mean(), 2)},
    {"anomaly": "OCCUPATION_TYPE missing",
     "n": int(app["OCCUPATION_TYPE"].isna().sum()),
     "pct": round(100 * app["OCCUPATION_TYPE"].isna().mean(), 2)},
    {"anomaly": "FLAG_MOBIL constant",
     "n": int(app["FLAG_MOBIL"].nunique()), "pct": np.nan},
    {"anomaly": "CNT_FAM_MEMBERS < CNT_CHILDREN (logical violation)",
     "n": int((app["CNT_FAM_MEMBERS"] < app["CNT_CHILDREN"]).sum()), "pct": np.nan},
    {"anomaly": "AMT_INCOME_TOTAL above p99",
     "n": int((app["AMT_INCOME_TOTAL"] > app["AMT_INCOME_TOTAL"].quantile(0.99)).sum()),
     "pct": 1.0},
])
safe_export(anomalies, "04_anomaly_flags")

# --- Is OCCUPATION_TYPE missingness informative? ------------------------------
occ_missing = (
    app.assign(OCC_MISSING=app["OCCUPATION_TYPE"].isna())
       .groupby("NAME_INCOME_TYPE")
       .agg(n_clients=("ID", "nunique"), pct_occupation_missing=("OCC_MISSING", "mean"))
       .assign(pct_occupation_missing=lambda d: (100 * d.pct_occupation_missing).round(2))
       .reset_index()
)
safe_export(occ_missing, "05_occupation_missingness_by_income_type", count_col="n_clients",
            note="If missingness concentrates in Pensioner/unemployed, treat as a signal, not a gap.")


# =============================================================================
# === CELL 3 === BEHAVIORAL FEATURE ENGINEERING + LABEL RECONSTRUCTION
# =============================================================================
SEVERE_STATUSES = {"3", "4", "5"}
STATUS_WEIGHTS = {"0": 0.25, "1": 1.0, "2": 1.0, "3": 1.0, "4": 1.0, "5": 1.0,
                  "C": 0.0, "X": 0.0}
SEVERITY_RANK = {"X": -1, "C": 0, "0": 1, "1": 2, "2": 3, "3": 4, "4": 5, "5": 6}


def build_behavioral_panel(credit_df):
    d = credit_df.copy()
    d["WEIGHT"] = d["STATUS"].map(STATUS_WEIGHTS).fillna(0.0)
    d["SEVERITY"] = d["STATUS"].map(SEVERITY_RANK)
    d["IS_SEVERE"] = d["STATUS"].isin(SEVERE_STATUSES).astype(int)
    d["IS_ACTIVE"] = (d["STATUS"] != "X").astype(int)

    counts = (d.pivot_table(index="ID", columns="STATUS", values="MONTHS_BALANCE",
                            aggfunc="count", fill_value=0)
                .add_prefix("CNT_STATUS_").reset_index())

    base = d.groupby("ID").agg(
        MONTHS_OBSERVED=("MONTHS_BALANCE", "count"),
        FIRST_MONTH=("MONTHS_BALANCE", "min"),
        LAST_MONTH=("MONTHS_BALANCE", "max"),
        WARNING_SCORE=("WEIGHT", "sum"),
        SEVERE_MONTHS=("IS_SEVERE", "sum"),
        ACTIVE_MONTHS=("IS_ACTIVE", "sum"),
        MAX_SEVERITY=("SEVERITY", "max"),
    ).reset_index()

    panel = base.merge(counts, on="ID", how="left")

    # Primary score per competition rules: warnings / months observed
    panel["LATE_PCT_SCORE"] = panel["WARNING_SCORE"] / panel["MONTHS_OBSERVED"]
    # Sensitivity denominator: active (non-X) months only
    panel["LATE_PCT_SCORE_ACTIVE_DENOM"] = np.where(
        panel["ACTIVE_MONTHS"] > 0, panel["WARNING_SCORE"] / panel["ACTIVE_MONTHS"], np.nan)

    panel["HAS_SEVERE"] = (panel["SEVERE_MONTHS"] > 0).astype(int)
    panel["CREDIT_TENURE_MONTHS"] = panel["LAST_MONTH"] - panel["FIRST_MONTH"] + 1
    panel["UTILIZATION_RATE"] = panel["ACTIVE_MONTHS"] / panel["MONTHS_OBSERVED"]

    # Recency of worst event and trajectory (improving vs deteriorating)
    worst = (d.sort_values(["ID", "SEVERITY", "MONTHS_BALANCE"])
               .groupby("ID").tail(1)[["ID", "MONTHS_BALANCE"]]
               .rename(columns={"MONTHS_BALANCE": "MONTH_OF_WORST_STATUS"}))
    panel = panel.merge(worst, on="ID", how="left")
    panel["MONTHS_SINCE_WORST"] = -panel["MONTH_OF_WORST_STATUS"]

    def slope(g):
        g = g[g["SEVERITY"] >= 0]
        if len(g) < 3 or g["SEVERITY"].nunique() == 1:
            return 0.0
        return float(np.polyfit(g["MONTHS_BALANCE"], g["SEVERITY"], 1)[0])

    trend = d.groupby("ID", group_keys=False).apply(slope).rename("DELINQUENCY_TREND")
    panel = panel.merge(trend.reset_index(), on="ID", how="left")
    # Positive slope = severity rising toward the present = deteriorating
    panel["TRAJECTORY"] = pd.cut(panel["DELINQUENCY_TREND"],
                                 bins=[-np.inf, -0.02, 0.02, np.inf],
                                 labels=["Improving", "Stable", "Deteriorating"])
    return panel


panel = build_behavioral_panel(crd)

for c in ["CNT_STATUS_0", "CNT_STATUS_1", "CNT_STATUS_2", "CNT_STATUS_3",
          "CNT_STATUS_4", "CNT_STATUS_5", "CNT_STATUS_C", "CNT_STATUS_X"]:
    if c not in panel.columns:
        panel[c] = 0


def assign_risk(row):
    """Competition rules, with the High Risk population split into two causes."""
    if row["HAS_SEVERE"] == 1:
        return "High Risk - Delinquent", "Severe delinquency (3/4/5)"
    if row["CNT_STATUS_X"] == row["MONTHS_OBSERVED"]:
        return "High Risk - Dormant", "No credit utilization (all X)"
    if row["LATE_PCT_SCORE"] > 0.25:
        return "High Risk - Delinquent", "Late % score above 25%"
    return "Low Risk", "Score at or below 25%, no severe delinquency"


panel[["RISK_CLASS", "RISK_REASON"]] = panel.apply(
    lambda r: pd.Series(assign_risk(r)), axis=1)
panel["HIGH_RISK_FLAG"] = (panel["RISK_CLASS"] != "Low Risk").astype(int)

safe_export(
    panel.groupby(["RISK_CLASS", "RISK_REASON"])
         .agg(n_clients=("ID", "nunique"),
              avg_months_observed=("MONTHS_OBSERVED", "mean"),
              avg_utilization=("UTILIZATION_RATE", "mean"),
              avg_score=("LATE_PCT_SCORE", "mean"))
         .reset_index().round(4),
    "06_risk_class_composition", count_col="n_clients")


# =============================================================================
# === CELL 4 === LABEL RECONCILIATION AGAINST WORKSHEET 2
# =============================================================================
recon = panel.merge(risk[["ID", "COMMITTEE_STATUS", "COMMITTEE_SCORE",
                          "COMMITTEE_MONTHS_OBS"]], on="ID", how="inner")
recon["COMMITTEE_BINARY"] = (
    recon["COMMITTEE_STATUS"].astype(str).str.strip().str.lower()
         .str.contains("high").astype(int))

agreement = (pd.crosstab(recon["RISK_CLASS"], recon["COMMITTEE_STATUS"])
               .reset_index())
safe_export(agreement, "07_label_reconciliation_matrix",
            note="Any off-diagonal cell is a rule-interpretation gap worth a slide footnote.")

score_fit = pd.DataFrame([{
    "metric": "correlation(reconstructed score, committee score)",
    "value": round(float(recon["LATE_PCT_SCORE"].corr(recon["COMMITTEE_SCORE"])), 4)},
    {"metric": "mean absolute difference in score",
     "value": round(float((recon["LATE_PCT_SCORE"] - recon["COMMITTEE_SCORE"]).abs().mean()), 6)},
    {"metric": "binary label agreement rate",
     "value": round(float((recon["HIGH_RISK_FLAG"] == recon["COMMITTEE_BINARY"]).mean()), 4)},
])
safe_export(score_fit, "08_score_reconciliation")


# =============================================================================
# === CELL 5 === APPLICATION FEATURE ENGINEERING
# =============================================================================
def engineer_application(df):
    d = df.copy()
    d["AGE_YEARS"] = (-d["DAYS_BIRTH"] / 365.25).round(1)
    d["NOT_CURRENTLY_EMPLOYED"] = (d["DAYS_EMPLOYED"] > 0).astype(int)
    d["EMPLOYMENT_YEARS"] = np.where(
        d["DAYS_EMPLOYED"] > 0, np.nan, (-d["DAYS_EMPLOYED"] / 365.25).round(2))

    d["AGE_BAND"] = pd.cut(d["AGE_YEARS"], [0, 25, 35, 45, 55, 65, 200],
                           labels=["<25", "25-34", "35-44", "45-54", "55-64", "65+"],
                           right=False)
    d["TENURE_BAND"] = pd.cut(d["EMPLOYMENT_YEARS"], [0, 1, 3, 7, 15, 100],
                              labels=["<1 yr", "1-3 yr", "3-7 yr", "7-15 yr", "15+ yr"],
                              right=False)
    d["TENURE_BAND"] = d["TENURE_BAND"].cat.add_categories("Not employed").fillna("Not employed")

    d["LOG_INCOME"] = np.log1p(d["AMT_INCOME_TOTAL"])
    d["INCOME_PER_MEMBER"] = d["AMT_INCOME_TOTAL"] / d["CNT_FAM_MEMBERS"].clip(lower=1)
    d["INCOME_DECILE"] = pd.qcut(d["AMT_INCOME_TOTAL"], 10, labels=False,
                                 duplicates="drop") + 1

    car = (d["FLAG_OWN_CAR"].astype(str).str.upper() == "Y").astype(int)
    realty = (d["FLAG_OWN_REALTY"].astype(str).str.upper() == "Y").astype(int)
    d["ASSET_SCORE"] = car + realty
    d["ASSET_PROFILE"] = np.select(
        [(car == 1) & (realty == 1), (car == 0) & (realty == 1),
         (car == 1) & (realty == 0)],
        ["Car + Realty", "Realty only", "Car only"], default="No assets")

    d["CONTACTABILITY_INDEX"] = (d["FLAG_WORK_PHONE"] + d["FLAG_PHONE"] + d["FLAG_EMAIL"])
    d["HAS_CHILDREN"] = (d["CNT_CHILDREN"] > 0).astype(int)
    d["CHILDREN_BAND"] = d["CNT_CHILDREN"].clip(upper=3).map(
        {0: "0", 1: "1", 2: "2", 3: "3+"})
    d["OCCUPATION_TYPE"] = d["OCCUPATION_TYPE"].fillna("Not disclosed")
    return d


app_fe = engineer_application(app)
master = app_fe.merge(
    panel[["ID", "RISK_CLASS", "RISK_REASON", "HIGH_RISK_FLAG", "MONTHS_OBSERVED",
           "LATE_PCT_SCORE", "UTILIZATION_RATE", "SEVERE_MONTHS", "MAX_SEVERITY",
           "MONTHS_SINCE_WORST", "DELINQUENCY_TREND", "TRAJECTORY",
           "CREDIT_TENURE_MONTHS"]],
    on="ID", how="inner")
local_save(master, "master_client_level")

print(f"\nModeling population: {len(master):,} clients "
      f"({len(app):,} applications joined to {panel['ID'].nunique():,} credit histories)")

CATEGORICAL_FEATURES = APP_CATEGORICAL + [
    "AGE_BAND", "TENURE_BAND", "ASSET_PROFILE", "CHILDREN_BAND"]
CONTINUOUS_FEATURES = [
    "AGE_YEARS", "EMPLOYMENT_YEARS", "AMT_INCOME_TOTAL", "LOG_INCOME",
    "INCOME_PER_MEMBER", "CNT_CHILDREN", "CNT_FAM_MEMBERS",
    "CONTACTABILITY_INDEX", "ASSET_SCORE", "MONTHS_OBSERVED"]


# =============================================================================
# === CELL 6 === UNIVARIATE PROFILING BY RISK CLASS
# =============================================================================
def profile_by_class(df, feature, class_col="RISK_CLASS"):
    g = df.groupby(class_col)[feature]
    out = pd.DataFrame({
        "feature": feature,
        "n": g.count(), "mean": g.mean(), "std": g.std(),
        "p10": g.quantile(.10), "p25": g.quantile(.25), "median": g.median(),
        "p75": g.quantile(.75), "p90": g.quantile(.90),
    }).reset_index().round(3)
    return out


cont_profiles = pd.concat(
    [profile_by_class(master, f) for f in CONTINUOUS_FEATURES], ignore_index=True)
safe_export(cont_profiles, "09_continuous_profile_by_class", count_col="n")

cat_profiles = []
for f in CATEGORICAL_FEATURES:
    t = (master.groupby([f, "RISK_CLASS"])["ID"].nunique()
               .unstack(fill_value=0))
    t["n_clients"] = t.sum(axis=1)
    t["high_risk_rate"] = (t.drop(columns=["n_clients"])
                             .filter(like="High Risk").sum(axis=1) / t["n_clients"]).round(4)
    t["pct_of_portfolio"] = (t["n_clients"] / t["n_clients"].sum()).round(4)
    t = t.reset_index().rename(columns={f: "level"})
    t.insert(0, "feature", f)
    cat_profiles.append(t)
cat_profiles = pd.concat(cat_profiles, ignore_index=True)
safe_export(cat_profiles, "10_categorical_profile_by_class", count_col="n_clients")


# =============================================================================
# === CELL 7 === CATEGORICAL TESTS: CHI-SQUARE, CRAMER'S V, ADJUSTED RESIDUALS
# =============================================================================
def cramers_v(ct):
    chi2 = stats.chi2_contingency(ct)[0]
    n = ct.values.sum()
    r, k = ct.shape
    phi2 = chi2 / n
    phi2c = max(0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    rc = r - ((r - 1) ** 2) / (n - 1)
    kc = k - ((k - 1) ** 2) / (n - 1)
    denom = min(kc - 1, rc - 1)
    return float(np.sqrt(phi2c / denom)) if denom > 0 else np.nan


def adjusted_residuals(ct):
    chi2, p, dof, exp = stats.chi2_contingency(ct)
    n = ct.values.sum()
    row_p = ct.sum(axis=1).values.reshape(-1, 1) / n
    col_p = ct.sum(axis=0).values.reshape(1, -1) / n
    resid = (ct.values - exp) / np.sqrt(exp * (1 - row_p) * (1 - col_p))
    return pd.DataFrame(resid, index=ct.index, columns=ct.columns)


def categorical_test_suite(df, features, target="HIGH_RISK_FLAG"):
    results, residuals = [], []
    for f in features:
        ct = pd.crosstab(df[f], df[target])
        if ct.shape[0] < 2 or ct.values.min() == 0 and (ct.values < 5).mean() > 0.2:
            note = "sparse cells - interpret with caution"
        else:
            note = ""
        chi2, p, dof, _ = stats.chi2_contingency(ct)
        v = cramers_v(ct)
        results.append({
            "feature": f, "levels": ct.shape[0], "chi2": round(chi2, 2),
            "dof": dof, "p_value": p, "cramers_v": round(v, 4),
            "effect_size": ("negligible" if v < 0.1 else "small" if v < 0.2
                            else "moderate" if v < 0.3 else "large"),
            "note": note,
        })
        ar = adjusted_residuals(ct).round(2).reset_index()
        ar.insert(0, "feature", f)
        ar = ar.rename(columns={f: "level"})
        residuals.append(ar)

    res = pd.DataFrame(results).sort_values("cramers_v", ascending=False)
    # Bonferroni control for the family of tests
    res["bonferroni_alpha"] = 0.05 / len(res)
    res["significant_after_correction"] = res["p_value"] < res["bonferroni_alpha"]
    return res, pd.concat(residuals, ignore_index=True)


cat_tests, cat_resid = categorical_test_suite(master, CATEGORICAL_FEATURES)
safe_export(cat_tests, "11_chisquare_cramersv",
            note="Rank by Cramer's V, not p-value. At this n nearly everything is 'significant'.")
safe_export(cat_resid, "12_adjusted_residuals",
            note="|residual| > 2 marks the specific level driving the association.")


# =============================================================================
# === CELL 8 === CONTINUOUS TESTS: MANN-WHITNEY, EFFECT SIZE, KS, DECILES
# =============================================================================
def continuous_test_suite(df, features, target="HIGH_RISK_FLAG"):
    rows = []
    for f in features:
        a = df.loc[df[target] == 0, f].dropna()
        b = df.loc[df[target] == 1, f].dropna()
        if len(a) < 30 or len(b) < 30:
            continue
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        rb = 1 - (2 * u) / (len(a) * len(b))          # rank-biserial correlation
        ks, ks_p = stats.ks_2samp(a, b)
        pooled = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) /
                         (len(a) + len(b) - 2))
        d = (b.mean() - a.mean()) / pooled if pooled > 0 else np.nan
        rows.append({
            "feature": f, "n_low_risk": len(a), "n_high_risk": len(b),
            "median_low": round(a.median(), 2), "median_high": round(b.median(), 2),
            "mean_low": round(a.mean(), 2), "mean_high": round(b.mean(), 2),
            "mannwhitney_p": p, "rank_biserial": round(float(rb), 4),
            "cohens_d": round(float(d), 4), "ks_statistic": round(float(ks), 4),
            "direction": "higher in High Risk" if b.median() > a.median() else "higher in Low Risk",
        })
    out = pd.DataFrame(rows)
    out["abs_effect"] = out["rank_biserial"].abs()
    return out.sort_values("abs_effect", ascending=False).drop(columns="abs_effect")


cont_tests = continuous_test_suite(master, CONTINUOUS_FEATURES)
safe_export(cont_tests, "13_continuous_tests")


def decile_risk_table(df, feature, target="HIGH_RISK_FLAG", q=10):
    d = df[[feature, target]].dropna().copy()
    d["bin"] = pd.qcut(d[feature], q, duplicates="drop")
    t = (d.groupby("bin")
           .agg(n_clients=(target, "size"), high_risk_rate=(target, "mean"))
           .reset_index())
    t["bin"] = t["bin"].astype(str)
    t["high_risk_rate"] = t["high_risk_rate"].round(4)
    t["index_vs_portfolio"] = (t["high_risk_rate"] / d[target].mean()).round(3)
    t.insert(0, "feature", feature)
    return t


decile_tables = pd.concat(
    [decile_risk_table(master, f) for f in
     ["AMT_INCOME_TOTAL", "AGE_YEARS", "EMPLOYMENT_YEARS", "INCOME_PER_MEMBER",
      "MONTHS_OBSERVED"]],
    ignore_index=True)
safe_export(decile_tables, "14_decile_risk_tables", count_col="n_clients",
            note="index_vs_portfolio = segment risk rate / portfolio risk rate.")


# =============================================================================
# === CELL 9 === WEIGHT OF EVIDENCE / INFORMATION VALUE
# =============================================================================
def woe_iv(df, feature, target="HIGH_RISK_FLAG", bins=10, categorical=False):
    d = df[[feature, target]].dropna().copy()
    d["bin"] = d[feature].astype(str) if categorical else \
        pd.qcut(d[feature], bins, duplicates="drop").astype(str)

    g = d.groupby("bin").agg(n=(target, "size"), bad=(target, "sum")).reset_index()
    g["good"] = g["n"] - g["bad"]
    g["dist_good"] = (g["good"] + 0.5) / (g["good"].sum() + 0.5 * len(g))
    g["dist_bad"] = (g["bad"] + 0.5) / (g["bad"].sum() + 0.5 * len(g))
    g["woe"] = np.log(g["dist_good"] / g["dist_bad"])
    g["iv_contribution"] = (g["dist_good"] - g["dist_bad"]) * g["woe"]
    g["bad_rate"] = (g["bad"] / g["n"]).round(4)
    g.insert(0, "feature", feature)
    return g.round(4), float(g["iv_contribution"].sum())


woe_detail, iv_summary = [], []
for f in CONTINUOUS_FEATURES:
    try:
        det, iv = woe_iv(master, f, bins=10, categorical=False)
    except ValueError:
        continue
    woe_detail.append(det)
    iv_summary.append({"feature": f, "type": "continuous", "information_value": round(iv, 4)})
for f in CATEGORICAL_FEATURES:
    det, iv = woe_iv(master, f, categorical=True)
    woe_detail.append(det)
    iv_summary.append({"feature": f, "type": "categorical", "information_value": round(iv, 4)})

iv_df = pd.DataFrame(iv_summary).sort_values("information_value", ascending=False)
iv_df["predictive_strength"] = pd.cut(
    iv_df["information_value"], [-np.inf, 0.02, 0.1, 0.3, 0.5, np.inf],
    labels=["Not predictive", "Weak", "Medium", "Strong", "Suspicious - check leakage"])
safe_export(iv_df, "15_information_value_ranking",
            note="IV is the credit-industry standard for feature screening. Lead the drivers chart with this.")
safe_export(pd.concat(woe_detail, ignore_index=True), "16_woe_detail", count_col="n")


# =============================================================================
# === CELL 10 === LOGISTIC REGRESSION (ODDS RATIOS) + VIF
# =============================================================================
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

MODEL_CONTINUOUS = ["AGE_YEARS", "LOG_INCOME", "CNT_FAM_MEMBERS",
                    "CONTACTABILITY_INDEX", "ASSET_SCORE", "MONTHS_OBSERVED"]
MODEL_CATEGORICAL = ["CODE_GENDER", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
                     "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "TENURE_BAND"]


def build_design(df):
    X = df[MODEL_CONTINUOUS].copy()
    X = (X - X.mean()) / X.std()                      # standardized: OR per 1 SD
    X = pd.concat([X, pd.get_dummies(df[MODEL_CATEGORICAL], drop_first=True,
                                     dtype=float)], axis=1)
    X = sm.add_constant(X)
    return X.astype(float)


def run_logit(df, label, target="HIGH_RISK_FLAG"):
    d = df.dropna(subset=MODEL_CONTINUOUS + MODEL_CATEGORICAL + [target])
    X, y = build_design(d), d[target].astype(int)
    res = sm.Logit(y, X).fit(disp=False, maxiter=200)
    out = pd.DataFrame({
        "model": label,
        "term": res.params.index,
        "coefficient": res.params.values,
        "odds_ratio": np.exp(res.params.values),
        "ci_low": np.exp(res.conf_int()[0].values),
        "ci_high": np.exp(res.conf_int()[1].values),
        "p_value": res.pvalues.values,
    })
    out["significant"] = out["p_value"] < 0.05
    fit = pd.DataFrame([{"model": label, "n": int(res.nobs),
                         "pseudo_r2": round(res.prsquared, 4),
                         "llr_p_value": res.llr_pvalue}])
    return out.round(4), fit


logit_all, fit_all = run_logit(master, "Full portfolio (binary label)")
behavioral = master[master["RISK_CLASS"] != "High Risk - Dormant"]
logit_beh, fit_beh = run_logit(behavioral, "Behavioral only (dormant excluded)")

safe_export(pd.concat([logit_all, logit_beh], ignore_index=True), "17_logistic_odds_ratios",
            note="Compare the two models. Terms that flip or collapse were driven by the dormant group.")
safe_export(pd.concat([fit_all, fit_beh], ignore_index=True), "18_logistic_fit_statistics")

Xv = build_design(master.dropna(subset=MODEL_CONTINUOUS + MODEL_CATEGORICAL)).drop(columns="const")
vif = pd.DataFrame({
    "term": Xv.columns,
    "vif": [variance_inflation_factor(Xv.values, i) for i in range(Xv.shape[1])],
}).sort_values("vif", ascending=False).round(2)
safe_export(vif, "19_vif_multicollinearity",
            note="CNT_CHILDREN and CNT_FAM_MEMBERS are near-collinear; keep one.")


# =============================================================================
# === CELL 11 === TREE ENSEMBLE, PERMUTATION IMPORTANCE, GAINS / LIFT / KS
# =============================================================================
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             classification_report)

TREE_FEATURES = MODEL_CONTINUOUS + ["INCOME_PER_MEMBER", "CNT_CHILDREN"] + MODEL_CATEGORICAL


def fit_tree_model(df, label):
    d = df.dropna(subset=TREE_FEATURES + ["HIGH_RISK_FLAG"]).copy()
    X = d[TREE_FEATURES].copy()
    for c in MODEL_CATEGORICAL:
        X[c] = X[c].astype("category")
    y = d["HIGH_RISK_FLAG"].astype(int)

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=RANDOM_STATE)
    clf = HistGradientBoostingClassifier(
        categorical_features=[X.columns.get_loc(c) for c in MODEL_CATEGORICAL],
        max_depth=4, learning_rate=0.08, max_iter=300,
        class_weight="balanced", random_state=RANDOM_STATE)
    clf.fit(Xtr, ytr)
    p = clf.predict_proba(Xte)[:, 1]

    ks = stats.ks_2samp(p[yte == 1], p[yte == 0]).statistic
    metrics = pd.DataFrame([{
        "model": label, "n_train": len(Xtr), "n_test": len(Xte),
        "event_rate": round(float(y.mean()), 4),
        "roc_auc": round(roc_auc_score(yte, p), 4),
        "pr_auc": round(average_precision_score(yte, p), 4),
        "ks_statistic": round(float(ks), 4),
    }])

    perm = permutation_importance(clf, Xte, yte, n_repeats=10,
                                  random_state=RANDOM_STATE, scoring="roc_auc")
    imp = (pd.DataFrame({"model": label, "feature": X.columns,
                         "importance": perm.importances_mean,
                         "std": perm.importances_std})
             .sort_values("importance", ascending=False).round(5))

    gains = pd.DataFrame({"score": p, "actual": yte.values})
    gains["decile"] = pd.qcut(gains["score"].rank(method="first", ascending=False),
                              10, labels=range(1, 11)).astype(int)
    gains = (gains.groupby("decile")
                  .agg(n=("actual", "size"), bads=("actual", "sum"),
                       avg_score=("score", "mean")).reset_index())
    gains["bad_rate"] = (gains["bads"] / gains["n"]).round(4)
    gains["lift"] = (gains["bad_rate"] / yte.mean()).round(3)
    gains["cum_pct_bads_captured"] = (gains["bads"].cumsum() / gains["bads"].sum()).round(4)
    gains.insert(0, "model", label)
    return metrics, imp, gains


m1, i1, g1 = fit_tree_model(master, "Full portfolio")
m2, i2, g2 = fit_tree_model(behavioral, "Behavioral only")
safe_export(pd.concat([m1, m2], ignore_index=True), "20_model_performance")
safe_export(pd.concat([i1, i2], ignore_index=True), "21_permutation_importance")
safe_export(pd.concat([g1, g2], ignore_index=True), "22_gains_lift_table", count_col="n",
            note="Decile 1 lift is the single strongest number for the credit-extension pillar.")


# =============================================================================
# === CELL 12 === INTERPRETABLE SEGMENT RULES
# =============================================================================
from sklearn.tree import DecisionTreeClassifier, export_text

seg = master.dropna(subset=MODEL_CONTINUOUS).copy()
Xs = pd.get_dummies(seg[MODEL_CONTINUOUS + MODEL_CATEGORICAL],
                    drop_first=False, dtype=float)
ys = seg["HIGH_RISK_FLAG"].astype(int)

tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=max(100, int(0.01 * len(seg))),
                              class_weight="balanced", random_state=RANDOM_STATE)
tree.fit(Xs, ys)
print(export_text(tree, feature_names=list(Xs.columns), max_depth=3))

seg["LEAF"] = tree.apply(Xs)
leaf_summary = (seg.groupby("LEAF")
                   .agg(n_clients=("ID", "nunique"),
                        high_risk_rate=("HIGH_RISK_FLAG", "mean"),
                        median_income=("AMT_INCOME_TOTAL", "median"),
                        median_age=("AGE_YEARS", "median"),
                        median_tenure_years=("EMPLOYMENT_YEARS", "median"))
                   .reset_index())
leaf_summary["pct_of_portfolio"] = (leaf_summary["n_clients"] / len(seg)).round(4)
leaf_summary["risk_index"] = (leaf_summary["high_risk_rate"] / ys.mean()).round(3)
safe_export(leaf_summary.round(4), "23_decision_tree_segments", count_col="n_clients",
            note="Paste the printed rule text into the deck. These become the named segments.")


# =============================================================================
# === CELL 13 === SENSITIVITY: OBSERVATION WINDOW + DORMANT EXCLUSION
# =============================================================================
master["OBS_WINDOW_BAND"] = pd.cut(
    master["MONTHS_OBSERVED"], [0, 3, 6, 12, 24, 1000],
    labels=["1-3 mo", "4-6 mo", "7-12 mo", "13-24 mo", "25+ mo"])

window = (master.groupby("OBS_WINDOW_BAND")
                .agg(n_clients=("ID", "nunique"),
                     high_risk_rate=("HIGH_RISK_FLAG", "mean"),
                     dormant_rate=("RISK_CLASS", lambda s: (s == "High Risk - Dormant").mean()),
                     delinquent_rate=("RISK_CLASS", lambda s: (s == "High Risk - Delinquent").mean()),
                     mean_score=("LATE_PCT_SCORE", "mean"))
                .reset_index().round(4))
safe_export(window, "24_observation_window_sensitivity", count_col="n_clients",
            note="If risk rate falls as the window lengthens, short-history clients are being penalized by the denominator.")

comparison = []
for name, frame in [("Full portfolio", master), ("Behavioral only", behavioral)]:
    for f in ["NAME_EDUCATION_TYPE", "NAME_INCOME_TYPE", "TENURE_BAND", "ASSET_PROFILE"]:
        ct = pd.crosstab(frame[f], frame["HIGH_RISK_FLAG"])
        comparison.append({"population": name, "feature": f,
                           "cramers_v": round(cramers_v(ct), 4),
                           "n": int(ct.values.sum())})
safe_export(pd.DataFrame(comparison), "25_dormant_exclusion_sensitivity",
            note="Features whose Cramer's V collapses here were describing dormancy, not credit behavior.")

dormant_profile = (master.assign(IS_DORMANT=(master["RISK_CLASS"] == "High Risk - Dormant").astype(int))
                         .groupby(["NAME_INCOME_TYPE", "ASSET_PROFILE"])
                         .agg(n_clients=("ID", "nunique"),
                              dormant_rate=("IS_DORMANT", "mean"),
                              median_income=("AMT_INCOME_TOTAL", "median"))
                         .reset_index().round(4))
safe_export(dormant_profile, "26_dormant_population_profile", count_col="n_clients",
            note="Evidence for the 'dormant is not delinquent' recommendation.")


# =============================================================================
# === CELL 14 === TABLEAU EXTRACT BUILDER (STAYS LOCAL)
# =============================================================================
TABLEAU_COLS = [
    "ID", "RISK_CLASS", "RISK_REASON", "HIGH_RISK_FLAG", "CODE_GENDER",
    "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "ASSET_PROFILE", "ASSET_SCORE",
    "CNT_CHILDREN", "CHILDREN_BAND", "CNT_FAM_MEMBERS", "AMT_INCOME_TOTAL",
    "INCOME_DECILE", "INCOME_PER_MEMBER", "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE", "AGE_YEARS", "AGE_BAND", "EMPLOYMENT_YEARS",
    "TENURE_BAND", "NOT_CURRENTLY_EMPLOYED", "CONTACTABILITY_INDEX",
    "MONTHS_OBSERVED", "OBS_WINDOW_BAND", "LATE_PCT_SCORE", "UTILIZATION_RATE",
    "SEVERE_MONTHS", "MONTHS_SINCE_WORST", "DELINQUENCY_TREND", "TRAJECTORY",
]
extract = master[[c for c in TABLEAU_COLS if c in master.columns]].copy()
extract.to_csv(LOCAL_DIR / "tableau_client_extract.csv", index=False)
print(f"\n[LOCAL ONLY] tableau_client_extract.csv | {len(extract):,} rows, "
      f"{extract.shape[1]} columns -> connect Tableau to this file")

print("\n" + "=" * 70)
print("SHAREABLE AGGREGATE OUTPUTS IN /content/exports:")
for f in sorted(p.name for p in EXPORT_DIR.glob('*.csv')):
    print("   ", f)
print("=" * 70)


# =============================================================================
# PHASE 2 - EARLY-WARNING BEHAVIOUR, MODEL COMPARISON, POLICY GROUPS
#
# Everything below was developed after the Phase 1 run and produces the numbers
# behind the final recommendation: the four policy tiers, the three-model AUC
# comparison, and the screening of every application field against ACTUAL
# serious delinquency rather than the competition's risk label.
#
# Depends on CELL 0-5 having run (crd, panel, master, woe_iv, safe_export).
# =============================================================================

# display() exists in Colab; fall back to print when run as a plain script.
try:
    display
except NameError:
    display = print


# =============================================================================
# === CELL 15 === EARLY-WARNING WINDOW: MONTHS 1-6 VERSUS MONTHS 7+
# =============================================================================

# Does what a client does in months 1-6 predict trouble later?
# Restricted to clients with at least 12 months of history.

crd_ranked = crd.merge(
    panel[["ID", "FIRST_MONTH", "MONTHS_OBSERVED"]], on="ID", how="left")
crd_ranked["MONTH_INDEX"] = crd_ranked["MONTHS_BALANCE"] - crd_ranked["FIRST_MONTH"]

eligible = panel.loc[panel["MONTHS_OBSERVED"] >= 12, "ID"]
early = crd_ranked[(crd_ranked["ID"].isin(eligible)) & (crd_ranked["MONTH_INDEX"] < 6)]
later = crd_ranked[(crd_ranked["ID"].isin(eligible)) & (crd_ranked["MONTH_INDEX"] >= 6)]

early_prof = early.groupby("ID").agg(
    early_late_months=("STATUS", lambda s: s.isin(["0", "1", "2"]).sum()),
    early_active_months=("STATUS", lambda s: (s != "X").sum()),
    early_worst=("STATUS", lambda s: max(SEVERITY_RANK[v] for v in s)),
).reset_index()

later_prof = later.groupby("ID").agg(
    later_severe=("STATUS", lambda s: int(s.isin(["3", "4", "5"]).any())),
    later_late_months=("STATUS", lambda s: s.isin(["0", "1", "2"]).sum()),
).reset_index()

ew = early_prof.merge(later_prof, on="ID")
ew["early_signal"] = pd.cut(
    ew["early_late_months"], [-1, 0, 1, 2, 99],
    labels=["0 late months", "1 late month", "2 late months", "3+ late months"])

table = (ew.groupby("early_signal")
           .agg(n_clients=("ID", "nunique"),
                pct_later_severe=("later_severe", "mean"),
                avg_later_late_months=("later_late_months", "mean"))
           .reset_index().round(4))
table["lift_vs_base"] = (table["pct_later_severe"] / ew["later_severe"].mean()).round(2)
display(safe_export(table, "29_early_warning", count_col="n_clients"))

# Does being inactive early predict staying inactive?
ew["early_dormant"] = (ew["early_active_months"] == 0).astype(int)
dorm = (ew.groupby("early_dormant")
          .agg(n_clients=("ID", "nunique"),
               pct_later_severe=("later_severe", "mean"),
               avg_later_late_months=("later_late_months", "mean"))
          .reset_index().round(4))
display(safe_export(dorm, "30_early_dormancy_persistence", count_col="n_clients"))


# =============================================================================
# === CELL 16 === CORRECTED EARLY-WARNING TEST (30+ DAYS) + MILD-LATENESS NULL
# =============================================================================

# Corrected early-warning test.
# Real warning = 30+ days late (status 1-5). Status 0 is 1-29 days and is normal.
# Inactive clients excluded so we compare like with like.

early_prof = early.groupby("ID").agg(
    early_active=("STATUS", lambda s: (s != "X").sum()),
    early_mild=("STATUS", lambda s: (s == "0").sum()),
    early_30plus=("STATUS", lambda s: s.isin(["1", "2", "3", "4", "5"]).sum()),
).reset_index()

later_prof = later.groupby("ID").agg(
    later_months=("STATUS", "size"),
    later_severe=("STATUS", lambda s: int(s.isin(["3", "4", "5"]).any())),
    later_30plus_months=("STATUS", lambda s: s.isin(["1", "2", "3", "4", "5"]).sum()),
).reset_index()

ew = early_prof.merge(later_prof, on="ID")
active = ew[ew["early_active"] > 0].copy()          # drop never-used accounts

active["early_band"] = pd.cut(
    active["early_30plus"], [-1, 0, 1, 2, 99],
    labels=["None", "1 month 30+", "2 months 30+", "3+ months 30+"])

t29 = (active.groupby("early_band")
             .agg(n_clients=("ID", "nunique"),
                  pct_later_severe=("later_severe", "mean"),
                  avg_later_30plus_months=("later_30plus_months", "mean"))
             .reset_index().round(4))
t29["lift_vs_base"] = (t29["pct_later_severe"] / active["later_severe"].mean()).round(2)
display(safe_export(t29, "29b_early_warning_corrected", count_col="n_clients"))

# Does being mildly late (1-29 days) mean anything on its own?
clean = active[active["early_30plus"] == 0].copy()
clean["mild_band"] = pd.cut(clean["early_mild"], [-1, 0, 2, 6],
                            labels=["Never late", "1-2 mild", "3+ mild"])
t31 = (clean.groupby("mild_band")
            .agg(n_clients=("ID", "nunique"),
                 pct_later_severe=("later_severe", "mean"),
                 avg_later_30plus_months=("later_30plus_months", "mean"))
            .reset_index().round(4))
display(safe_export(t31, "31_mild_lateness_test", count_col="n_clients"))

# The numbers that drive the recommendation
flag = active["early_30plus"] > 0
t32 = pd.DataFrame([{
    "pct_of_accounts_flagged_for_review": round(flag.mean(), 4),
    "later_severe_rate_if_flagged": round(active.loc[flag, "later_severe"].mean(), 4),
    "later_severe_rate_if_not_flagged": round(active.loc[~flag, "later_severe"].mean(), 4),
    "share_of_future_severe_caught": round(
        active.loc[flag, "later_severe"].sum() / active["later_severe"].sum(), 4),
    "portfolio_base_rate": round(active["later_severe"].mean(), 4),
}])
display(safe_export(t32, "32_early_review_tradeoff"))


# =============================================================================
# === CELL 17 === REVIEW VOLUMES + FLAG CONSISTENCY ACROSS DEMOGRAPHICS
# =============================================================================

# 1. Translate 49% capture into client counts for the executive slide.
#    (Still aggregate-only; no client rows.)
n_flagged = int((active["early_30plus"] > 0).sum())
n_caught = int(active.loc[active["early_30plus"] > 0, "later_severe"].sum())
n_missed = int(active.loc[active["early_30plus"] == 0, "later_severe"].sum())
display(safe_export(pd.DataFrame([{
    "accounts_in_scope": len(active),
    "accounts_flagged": n_flagged,
    "future_severe_caught": n_caught,
    "future_severe_missed": n_missed,
    "healthy_accounts_flagged": n_flagged - n_caught,
}]), "33_review_volumes"))

# 2. Does the flag work the same across demographics?
#    A control that fails on one group is a fairness problem.
flagged = active.merge(master[["ID", "AGE_BAND", "CODE_GENDER",
                               "NAME_INCOME_TYPE"]], on="ID", how="left")
flagged["flag"] = (flagged["early_30plus"] > 0).astype(int)
for dim in ["AGE_BAND", "CODE_GENDER", "NAME_INCOME_TYPE"]:
    t = (flagged.groupby([dim, "flag"])
                .agg(n_clients=("ID", "nunique"),
                     later_severe_rate=("later_severe", "mean"))
                .reset_index().round(4))
    display(safe_export(t, f"34_flag_consistency_{dim.lower()}", count_col="n_clients"))


# =============================================================================
# === CELL 18 === THREE-MODEL COMPARISON: APPLICATION VS BEHAVIOUR VS COMBINED
# =============================================================================

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import HistGradientBoostingClassifier

def auc_of(X, y, label):
    """5-fold cross-validated AUC. 0.50 = coin flip, 1.00 = perfect."""
    X = pd.get_dummies(X, drop_first=False, dtype=float).fillna(-999)
    clf = HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.08, max_iter=250, random_state=RANDOM_STATE)
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    s = cross_val_score(clf, X, y, cv=cv, scoring="roc_auc")
    return {"model": label, "n_clients": len(y), "n_events": int(y.sum()),
            "auc_mean": round(s.mean(), 4), "auc_sd": round(s.std(), 4)}

APP_FIELDS = ["AGE_YEARS", "AMT_INCOME_TOTAL", "INCOME_PER_MEMBER",
              "CNT_FAM_MEMBERS", "CNT_CHILDREN", "ASSET_SCORE",
              "CONTACTABILITY_INDEX", "CODE_GENDER", "NAME_INCOME_TYPE",
              "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS",
              "NAME_HOUSING_TYPE", "TENURE_BAND"]

rows = []

# A: application data predicting the competition's High Risk label
rows.append(auc_of(master[APP_FIELDS], master["HIGH_RISK_FLAG"],
                   "A. Application data -> High Risk label"))

# B: application data predicting actual serious delinquency
rows.append(auc_of(master[APP_FIELDS], (master["SEVERE_MONTHS"] > 0).astype(int),
                   "B. Application data -> serious delinquency"))

# C and D use the early-behavior population
beh = active.merge(master[["ID"] + APP_FIELDS], on="ID", how="left")
EARLY = ["early_30plus", "early_mild", "early_active"]

rows.append(auc_of(beh[EARLY], beh["later_severe"],
                   "C. First 6 months of behavior -> later serious delinquency"))
rows.append(auc_of(beh[EARLY + APP_FIELDS], beh["later_severe"],
                   "D. Behavior + application data -> later serious delinquency"))

display(safe_export(pd.DataFrame(rows), "35_model_comparison"))


# =============================================================================
# === CELL 19 === FAIR COMPARISON, COMBINED-MODEL DRIVERS, IV VS ACTUAL DEFAULT
# =============================================================================

# B2: application data alone, same population and same target as C and D
rows = [auc_of(beh[APP_FIELDS], beh["later_severe"],
               "B2. Application only -> later serious delinquency (same population)")]
display(safe_export(pd.DataFrame(rows), "36_fair_comparison"))

# Which fields does the combined model actually use?
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance

Xd = pd.get_dummies(beh[EARLY + APP_FIELDS], drop_first=False, dtype=float).fillna(-999)
yd = beh["later_severe"]
Xtr, Xte, ytr, yte = train_test_split(Xd, yd, test_size=0.3, stratify=yd,
                                      random_state=RANDOM_STATE)
clf = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08,
                                     max_iter=250, random_state=RANDOM_STATE).fit(Xtr, ytr)
perm = permutation_importance(clf, Xte, yte, n_repeats=10,
                              random_state=RANDOM_STATE, scoring="roc_auc")
imp = (pd.DataFrame({"feature": Xd.columns, "importance": perm.importances_mean})
         .sort_values("importance", ascending=False).head(15).round(5))
display(safe_export(imp, "37_combined_model_drivers"))

# Screen each field against SERIOUS DELINQUENCY, the test we never ran
master["SEVERE_FLAG"] = (master["SEVERE_MONTHS"] > 0).astype(int)
iv_rows = []
for f in CONTINUOUS_FEATURES:
    try:
        _, iv = woe_iv(master, f, target="SEVERE_FLAG", bins=10, categorical=False)
        iv_rows.append({"feature": f, "type": "continuous", "iv_vs_severe": round(iv, 4)})
    except ValueError:
        pass
for f in CATEGORICAL_FEATURES:
    _, iv = woe_iv(master, f, target="SEVERE_FLAG", categorical=True)
    iv_rows.append({"feature": f, "type": "categorical", "iv_vs_severe": round(iv, 4)})
display(safe_export(pd.DataFrame(iv_rows).sort_values("iv_vs_severe", ascending=False),
                    "38_iv_vs_serious_delinquency"))


# =============================================================================
# === CELL 20 === EARLY TRAJECTORY SLOPE + USAGE CONTINUUM
# =============================================================================

# A. Early trajectory, computed from months 1-6 only (no outcome leakage)
early_win = crd_ranked[(crd_ranked["ID"].isin(eligible)) &
                       (crd_ranked["MONTH_INDEX"] < 6)].copy()
early_win["SEV"] = early_win["STATUS"].map(SEVERITY_RANK)

def early_slope(g):
    g = g[g["SEV"] >= 0]
    if len(g) < 3 or g["SEV"].nunique() == 1:
        return 0.0
    return float(np.polyfit(g["MONTH_INDEX"], g["SEV"], 1)[0])

slopes = (early_win.groupby("ID", group_keys=False).apply(early_slope)
          .rename("early_slope").reset_index())

tj = active.merge(slopes, on="ID", how="left")
tj["early_direction"] = pd.cut(tj["early_slope"], [-np.inf, -0.05, 0.05, np.inf],
                               labels=["Improving", "Flat", "Worsening"])

t39 = (tj[tj["early_30plus"] > 0]          # flagged accounts only
       .groupby("early_direction")
       .agg(n_clients=("ID", "nunique"),
            later_severe_rate=("later_severe", "mean"),
            avg_later_30plus=("later_30plus_months", "mean"))
       .reset_index().round(4))
display(safe_export(t39, "39_trajectory_within_flagged", count_col="n_clients"))

# B. The usage continuum, not just all-X vs not
tj["early_usage"] = tj["early_active"] / 6
tj["usage_band"] = pd.cut(tj["early_usage"], [-0.01, 0.0, 0.33, 0.66, 1.01],
                          labels=["Never used (0 of 6)", "Light (1-2 of 6)",
                                  "Moderate (3-4 of 6)", "Heavy (5-6 of 6)"])

t40 = (tj.groupby("usage_band")
       .agg(n_clients=("ID", "nunique"),
            later_severe_rate=("later_severe", "mean"),
            later_active_months=("later_30plus_months", "mean"),
            pct_flagged=("early_30plus", lambda s: (s > 0).mean()))
       .reset_index().round(4))
display(safe_export(t40, "40_usage_continuum", count_col="n_clients"))

# C. Does light early usage persist, or do those clients ramp up?
t41 = (tj.merge(master[["ID", "UTILIZATION_RATE", "AMT_INCOME_TOTAL",
                        "NAME_INCOME_TYPE"]], on="ID", how="left")
       .groupby("usage_band")
       .agg(n_clients=("ID", "nunique"),
            lifetime_utilization=("UTILIZATION_RATE", "mean"),
            median_income=("AMT_INCOME_TOTAL", "median"))
       .reset_index().round(4))
display(safe_export(t41, "41_usage_persistence", count_col="n_clients"))


# =============================================================================
# === CELL 21 === TIER BY DIRECTION
# =============================================================================

flagged_only = tj[tj["early_30plus"] > 0].copy()
flagged_only["tier"] = pd.cut(flagged_only["early_30plus"], [0, 1, 2, 99],
                              labels=["Tier 1", "Tier 2", "Tier 3"])
t42 = (flagged_only.groupby(["tier", "early_direction"])
       .agg(n_clients=("ID", "nunique"),
            later_severe_rate=("later_severe", "mean"))
       .reset_index().round(4))
display(safe_export(t42, "42_tier_by_direction", count_col="n_clients"))


# =============================================================================
# === CELL 22 === REFINED POLICY CAPTURE
# =============================================================================

grp = flagged_only.copy()
grp["policy_group"] = np.where(
    (grp["tier"] == "Tier 1") & (grp["early_direction"] != "Worsening"),
    "Release", "Intervene")

base_severe = active["later_severe"].sum()
t43 = (grp.groupby("policy_group")
       .agg(n_clients=("ID", "nunique"),
            severe_cases=("later_severe", "sum"),
            severe_rate=("later_severe", "mean"))
       .reset_index())
t43["pct_of_all_future_severe"] = (t43["severe_cases"] / base_severe).round(4)
display(safe_export(t43, "43_refined_policy_capture", count_col="n_clients"))


# =============================================================================
# === CELL 23 === POLICY GROUPS + TABLEAU EXTRACT V3
# =============================================================================

# Early-window behaviour, trajectory, and the four policy groups
early_cols = active[["ID", "early_30plus", "early_mild", "early_active",
                     "later_severe", "later_30plus_months"]].copy()
early_cols = early_cols.merge(
    tj[["ID", "early_slope", "early_direction"]], on="ID", how="left")

early_cols["EARLY_WARNING_FLAG"] = (early_cols["early_30plus"] > 0).astype(int)
early_cols["EARLY_WARNING_TIER"] = pd.cut(
    early_cols["early_30plus"], [-1, 0, 1, 2, 99],
    labels=["No flag", "Tier 1", "Tier 2", "Tier 3"])

early_cols["POLICY_GROUP"] = np.select(
    [(early_cols["early_30plus"] == 0),
     (early_cols["early_30plus"] == 1) & (early_cols["early_direction"] != "Worsening"),
     (early_cols["early_30plus"] == 1),
     (early_cols["early_30plus"] == 2)],
    ["0. Not flagged",
     "1. Release - already curing",
     "2. Monitor - worsening",
     "3. Review"],
    default="4. Hold increases")

early_cols["RELEASE_ELIGIBLE"] = (
    early_cols["POLICY_GROUP"] == "1. Release - already curing").astype(int)

extract = (master[[c for c in TABLEAU_COLS if c in master.columns]]
           .merge(early_cols, on="ID", how="left"))
extract["IN_BEHAVIORAL_SCOPE"] = extract["EARLY_WARNING_FLAG"].notna().astype(int)
extract["EARLY_WARNING_FLAG"] = extract["EARLY_WARNING_FLAG"].fillna(-1)
extract["RELEASE_ELIGIBLE"] = extract["RELEASE_ELIGIBLE"].fillna(0)
extract = extract.drop(columns=["ID"])          # Tableau never needs it
extract.to_csv(LOCAL_DIR / "tableau_extract_v3.csv", index=False)

# Sanity check before you open Tableau
print(extract.shape)
print(extract["POLICY_GROUP"].value_counts(dropna=False))

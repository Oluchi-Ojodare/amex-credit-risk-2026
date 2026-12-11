# Amex Credit Risk Analytics, Fall 2026

**Second place, American Express Credit Risk Business Analytics Competition.**
MSBA team entry, University of Arizona.

> Independent student competition project. It is not affiliated with, endorsed by or
> connected to American Express. The client data supplied for the competition is not
> included in this repository (see [Data](#data)).

## The answer in brief

American Express labels 15.1% of its portfolio High Risk and has no systematic way to
turn that label into account-management decisions. We found that the label hides two
populations that need opposite responses, that the application form says almost nothing
about who will actually default, and that **six months of payment behaviour does**.

Our recommendation reviews **4.6% of the portfolio and identifies 47.7% of future
serious delinquencies**, roughly ten times the concentration of a random sample of the
same size. (The 47.7% is an in-sample figure. See [Limitations](#limitations).)

| | |
| --- | --- |
| **Question** | How should the issuer prioritise account-management attention across its High Risk portfolio? |
| **Data** | 36,457 clients, 777,715 monthly credit records, three files joined one to one on client ID |
| **Scope** | Existing accounts, after account opening. It cannot speak to rejected applicants. |
| **Outcome studied** | Serious delinquency: reaching 90 or more days past due (302 clients) |

## How the analysis ran

| Step | What we did | What it showed |
| --- | --- | --- |
| 1. Integrity audit | Joined the three files, checked for duplicates and loss, found placeholder values that would distort the analysis, and treated missingness as possible signal rather than error | The files join one to one with nothing lost |
| 2. Label reconstruction | Rebuilt the High Risk and Low Risk labels from the original scoring components and the three classification rules | **100% agreement** across 36,457 clients, and the rebuilt score correlates 0.96 with the supplied one. We are analysing the outcome the issuer actually assigned. |
| 3. Feature engineering | Built behavioural features from the credit records and application features from the application records. Inputs come from months 1 to 6 and outcomes from month 7 onward, with no overlap. | Behavioural work uses the 20,990 clients with at least twelve months of history |
| 4. Univariate and multivariate testing | Chi-square, Cramér's V, Mann-Whitney, KS, Weight of Evidence and Information Value, logistic regression with VIF, tree ensembles with permutation importance | No application field carries meaningful information about the High Risk label |
| 5. Early-warning window | Compared months 1 to 6 against months 7 onward, then tested 30-plus-day lateness against milder lateness | Early serious lateness predicts later default. Lateness under 30 days does not. |
| 6. Model comparison | Application only, payment behaviour only, and both combined, scored against actual serious delinquency | Behaviour beats the application form, and combining them is best |
| 7. Policy groups | Crossed the number of early slips with the direction of travel to form four tiers | Direction separates accounts that look identical by count |
| 8. Compliance screens | Ran seven fair-lending and ability-to-pay tests on the proposed rule (see [below](#fair-lending-checks)) | The flag does not leak age or gender |
| 9. Option scoring | Scored four policy directions against six weighted criteria | The behavioural framework wins, and tighter demographic rules rank below doing nothing |

## What we found

### 1. The High Risk label holds two populations

Of 5,516 clients labelled High Risk, **3,347 have never used the card**, and only 302
ever reached 90 days past due. The non-users average twenty months of observation, so
this is sustained non-engagement and not thin files. They earn roughly 25 to 40% more
than the portfolio median and default at a rate comparable to the wider portfolio. They
need an activation response, not loss mitigation.

![High Risk composition](figures/01_high_risk_composition.png)

Income explains engagement but not payment risk: across the income deciles, dormancy
rises by about 40% while late-payment rates barely move. One decile (133 clients) was
too small to read and is excluded.

### 2. The application form separates almost nothing

All 22 application fields score below 0.02 Information Value against the High Risk
classification. Education, marital status and car ownership also fail significance
testing. Employment tenure is the one exception, and only when measured against
*actual* serious delinquency, where it jumps from 0.007 to 0.137.

![Information Value of application fields](figures/02_information_value.png)

### 3. Early payment behaviour predicts default

Three behavioural fields beat the much larger application-only feature set, and
combining the two is best.

![Model comparison](figures/03_model_comparison.png)

Observation length scores 0.728 against serious delinquency and is excluded as leakage
rather than reported as a driver. An account observed for four months cannot reach 90
days past due, while one observed for fifty has many chances.

### 4. Direction matters as much as frequency

A month 30 or more days late in an account's first six, crossed with whether the
account is recovering or deteriorating, gives four policy tiers.

![Policy tiers](figures/04_policy_tiers.png)

| Policy group | Accounts | Later serious delinquency | Recommended action |
| --- | --- | --- | --- |
| One slip, recovering | 535 | 0.56% | Normal treatment |
| One slip, deteriorating | 413 | 7.51% | Closer monitoring |
| Two slips | 331 | 8.46% | Account review at month six |
| Three or more slips | 217 | 24.88% | Review and tighter controls |

## Recommendations

The four pillars follow the competition brief: credit extension, credit assessment,
risk management and client segmentation.

1. **Credit extension.** Keep the current approval process. Application data reaches
   only 0.69 against actual default, so tighter origination rules would decline sound
   applicants without catching the accounts that go bad. Apply early payment behaviour at
   the line-increase decision instead: defer proactive increases for accounts with two or
   more early slips, and treat one slip followed by recovery as no constraint.
2. **Credit assessment.** Give employment history more weight when judging actual
   default risk. Keep income as an input for line increases, because the ability-to-pay
   requirement still applies. Low predictive power is not permission to ignore a
   regulatory requirement.
3. **Risk management.** Use the four-tier framework above, and do not escalate accounts
   for payment delays under 30 days alone.
4. **Segmentation.** Treat the 3,347 non-users with customer activation, run as a scoped
   pilot because this data cannot size its value. Target intervention around behaviour,
   not demographics.

### Two deliberate non-actions

- **Lateness under 30 days triggers nothing.** Accounts that were only ever mildly late
  (1 to 29 days) later default at 0.55% to 0.64%, in line with the 0.62% portfolio
  baseline, so mild lateness carries no signal.
- **Pensioner status is not used.** Flagged pensioners reach 15.4% later delinquency
  against 7.8% overall, a real pattern. We decline to use it because pensioner status is
  an age proxy, and Regulation B permits age only inside a validated scoring system.

### Why not tighten the rules?

Four directions were scored from 1 to 5 against six weighted criteria. The behavioural
review framework scores **4.45**, activation alone 3.35, the status quo 2.35, and
demographic-based tightening **1.80**, below doing nothing.

![Policy option scoring matrix](figures/mcda_scoring_matrix.png)

## Fair-lending checks

`analysis/amex_compliance_tests.py` runs seven screens against the proposed rule:

| Test | Question |
| --- | --- |
| C1 Prohibited-variable audit | Does the rule use any ECOA prohibited basis? |
| C2 Elderly protection | Are clients aged 62 and over treated at least as favourably? |
| C3 Proxy leakage | Can protected status be inferred from the rule's inputs? |
| C4 Adverse impact ratios | Four-fifths screen across groups |
| C5 Performance consistency | Does the rule work equally well in every group? |
| C6 Ability-to-pay coverage | Are the required inputs present, and what is the under-21 population? |
| C7 Transparency | Can every flag be explained in one sentence? |

In the proxy-leakage test, a model given only the rule's inputs predicts gender at AUC
0.52 and age 62 and over at 0.53, against 0.50 for chance. The inputs therefore carry
essentially no protected-class signal. Marital status and gender are excluded from the
decision rules altogether. Tests C3 to C5 are
run as prudent internal controls, not as a claim about federal requirements, and the
legal citations in the script header should be verified with counsel before anyone
quotes them.

## Limitations

- **The 47.7% is in-sample.** The behavioural thresholds were chosen after seeing this
  data. A production control would need validating on a held-out population.
- **Few severe cases.** Only 302 clients reached 90 or more days past due, so rankings
  are reported rather than precise rates, and groups under thirty clients are suppressed.
- **Existing accounts only.** The data cannot show how the approach would perform among
  rejected applicants.
- **Activation value is unknown.** We can identify non-users but cannot establish the
  revenue or profitability of activating them.
- **Association, not causation.** These are useful patterns, not proof that one factor
  causes another.

## Repository

```
analysis/
  amex_phase1_eda_engine.py    Full pipeline, 24 cells. Phase 1 (cells 0-14) covers the
                               integrity audit, label reconstruction, feature engineering
                               and univariate testing. Phase 2 (cells 15-23) covers the
                               early-warning window, the three-model comparison, screening
                               against actual default, the trajectory slope and the four
                               policy groups.
  amex_compliance_tests.py     The seven ECOA and Reg B screens, including proxy-leakage testing
  AMEX_Credit_Risk_Phase1_EDA.ipynb   Full notebook with outputs (aggregates only)
figures/
  01_high_risk_composition.png    Charts above, drawn from the aggregate results
  02_information_value.png
  03_model_comparison.png
  04_policy_tiers.png
  mcda_scoring_matrix.png         Policy option scoring, four directions by six criteria
```

## Data

**Not included, and intentionally so.** The competition supplied the client records
under terms that do not permit redistribution, and the analysis ran under a
zero-raw-data policy throughout.

Every shareable output passed through a `safe_export()` guard that strips identifier
columns and suppresses any group under ten clients before writing. The notebook outputs
committed here are aggregates only.

To reproduce the analysis, place the two source workbooks in the path set by
`DATA_FOLDER` at the top of the engine script. It was written to run in Google Colab.

## Skills shown

Data integrity auditing and label reconstruction, feature engineering without leakage,
statistical testing, Information Value and Weight of Evidence, model comparison,
fair-lending and compliance testing, decision framing with weighted option scoring, and
translating findings into policy recommendations.

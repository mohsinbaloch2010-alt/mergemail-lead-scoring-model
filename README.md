# Lead-Scoring Model: Predicting Response to Outreach Campaigns

**Author:** Mohsin Baloch
**Tools:** Python, pandas, scikit-learn, matplotlib

## The Business Problem

I run RE'YAD LEY, a BPO/digital marketing agency, and recently sent a cold-email
campaign via MergeMail to 32 US appliance-repair businesses. Result: **0%
reply rate** (3 emails bounced due to mail-server issues; the remaining 29
delivered but got no response).

That raised a real question: what actually predicts whether a lead responds
to outreach, so future campaigns can be targeted rather than blasted?

## Why I Used a Different Dataset

32 leads with zero replies isn't enough signal to train a classifier — a
model needs real examples of *both* outcomes (responded / didn't) to learn
from. Rather than force a model onto data that couldn't support one, I used
the [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing)
(Moro et al., 2014) — 41,188 real telemarketing contacts from a Portuguese
bank, with the same underlying structure as my problem: a business
contacts a lead, and the lead either responds positively or doesn't.

The methodology below — feature engineering, leakage-aware feature
selection, evaluation — is exactly what I'd apply to a larger RE'YAD LEY
campaign once there's enough real volume to train on directly.

## Data Leakage Check

The raw dataset includes `duration` (length of the phone call). The
dataset's own documentation notes this is near-perfectly correlated with
the outcome (0-second calls never convert) — but duration is only known
**after** you've already made contact, so it's useless for predicting who
to contact in the first place. I dropped it. This mirrors a mistake to
avoid in real lead-scoring: only use features you'd actually know *before*
reaching out.

## Method

1. Cleaned and encoded 20 pre-contact features (demographics, contact
   channel, timing, prior campaign history, economic indicators)
2. One-hot encoded categoricals → 53 final features
3. Stratified 75/25 train/test split
4. Logistic Regression with `class_weight='balanced'` (target class is
   ~11% positive, realistic for cold outreach)
5. Evaluated with precision/recall/F1 and ROC-AUC (accuracy alone is
   misleading on imbalanced targets)

## Results

| Metric | Value |
|---|---|
| ROC-AUC | 0.805 |
| Recall (responded class) | 0.64 |
| Precision (responded class) | 0.37 |

An AUC of 0.80 means the model is genuinely good at ranking leads by
response likelihood — useful for prioritization even though precision on
the minority class is modest (expected, given real-world response rates
are inherently noisy).

**Business framing of the recall/precision tradeoff:** in cold outreach,
missing a real responder (false negative) usually costs more than wasting
an email on a non-responder (false positive). `class_weight='balanced'`
was chosen deliberately to catch more true responders at the cost of some
false positives — the right tradeoff when outreach is cheap and leads are
valuable.

## What Drives Response Likelihood

![Feature Importance](outputs/feature_importance.png)

Contact timing (specific months), broader economic conditions, and prior
campaign outcome were the strongest predictors — contact channel (phone
vs. cellular) and certain months moved the odds down. The direct
takeaway for outreach campaigns: **timing and channel matter as much as
message content**, and past interaction history is one of the strongest
signals available before you've even made contact.

![ROC Curve](outputs/roc_curve.png)

## Applying This Back to RE'YAD LEY

The features here don't map 1:1 onto email outreach, but the *categories*
do — and that's the reusable part:

| Bank marketing feature | RE'YAD LEY equivalent |
|---|---|
| Contact month/day | Email send day/time |
| Contact channel | Email vs. LinkedIn vs. phone |
| Prior campaign outcome | Has this lead been contacted before, and how did it go |
| Economic indicators | Industry/seasonal demand signals |

Once a RE'YAD LEY campaign has enough volume (100+ leads with a real mix
of responses), the same pipeline — leakage check, encoding, balanced
logistic regression, ROC-AUC evaluation, coefficient interpretation — can
be re-run directly on that data.

## Limitations

- This model is trained on bank telemarketing data, not email outreach to
  appliance-repair businesses — the *specific* coefficients don't transfer,
  only the *method* does.
- My original 32-lead campaign had zero replies, so I can't yet validate
  this approach against my own outreach results. That validation is the
  natural next step once a larger campaign runs.
- Precision on the "responded" class (0.37) means most predicted
  responders won't actually respond — the model is best used for ranking
  and prioritization, not as a hard yes/no filter.

## Files

- `lead_scoring_model.py` — full pipeline, runnable end-to-end
- `data/bank-additional-full.csv` — source dataset
- `outputs/feature_importance.png` — top factors chart
- `outputs/roc_curve.png` — model discrimination performance
- `outputs/metrics_report.txt` — full classification report
- `outputs/feature_coefficients.csv` — all 53 feature coefficients

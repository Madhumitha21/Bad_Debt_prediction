"""Bad Debt Risk Scanner: enter a Customer ID and get the bad-debt prediction.

Run:  python app.py      then open  http://127.0.0.1:5000
"""
import math
import time

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

from bad_debt_model import BadDebtModel, pretty

app = Flask(__name__)
model = BadDebtModel("model_artifacts")
if model.customers is None:
    raise SystemExit("model_artifacts/customers.csv.gz not found - run the notebook first.")

# Score the whole customer base once at start-up: gives instant look-ups and a portfolio percentile for every customer.
_t0 = time.time()
print("Scoring the customer base ...", flush=True)
_ALL = model.customers.drop(columns=[c for c in ("IS_BAD", "OUTCOME") if c in model.customers.columns])
_PROBS = pd.Series(model.predict_proba(_ALL), index=_ALL.index)
_SORTED = np.sort(_PROBS.values)
PORTFOLIO_MEAN = float(_PROBS.mean())
print(f"Ready: {len(_PROBS):,} customers scored in {time.time() - _t0:.0f}s", flush=True)

PROFILE = [("AGE_GROUP", "Age group"), ("RISK_SCORE", "Risk score"), ("SCORE_CR22", "Bureau score (CR22)"),
           ("NO_SCORE", "Bureau score (CR21)"), ("ENQUIRIES_12M", "Enquiries, last 12 months"),
           ("DEFAULTS_12M", "Defaults, last 12 months"), ("NO_ADDRESS_AT_MONTHS", "Months at address"),
           ("EMPLOYED_NO_MTHS", "Months employed"), ("NO_MONTHS_OLDEST_ACCOUNT", "Oldest account (months)"),
           ("LICENCE_CHECK", "Licence check"), ("OCCUPATION_DESC", "Occupation"), ("RESIDENTIAL", "Residential status")]


def clean(v):
    if v is None or (isinstance(v, float) and math.isnan(v)) or (not isinstance(v, str) and pd.isna(v)):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return round(float(v), 2)
    return str(v).strip() or None


def describe(customer_id):
    row = model.lookup(customer_id)
    if row is None:
        return None
    r = row.iloc[0]
    cid = int(r["Customer"])
    p = float(_PROBS.loc[cid])
    meta = model.meta
    lo, hi = meta["band_cutoffs"]
    band = "High" if p >= hi else "Medium" if p >= lo else "Low"
    ex = model.explain(row.drop(columns=[c for c in ("IS_BAD", "OUTCOME") if c in row.columns]), k=6)
    return {
        "found": True, "customer_id": cid, "prob_bad": round(p, 4), "risk_band": band,
        "flag_bad": bool(p >= meta["threshold"]), "threshold": meta["threshold"], "band_cutoffs": [lo, hi],
        "portfolio_rate": round(PORTFOLIO_MEAN, 4), "times_average": round(p / PORTFOLIO_MEAN, 2),
        "percentile": round(float(np.searchsorted(_SORTED, p, side="right")) / len(_SORTED) * 100, 1),
        "profile": [{"label": lab, "value": clean(r.get(col))} for col, lab in PROFILE],
        "drivers": ex["drivers"], "has_additional_info": bool(r.get("HAS_ADDITIONAL_INFO", 0)),
    }


@app.get("/")
def home():
    m = model.meta
    return render_template("index.html", model_name=m["model_name"], auc=round(m["test_metrics"]["auc"], 3),
                           n_customers=f"{len(_PROBS):,}", threshold=round(m["threshold"], 3))


@app.get("/api/customer/<customer_id>")
def api_customer(customer_id):
    out = describe(customer_id)
    if out is None:
        return jsonify(found=False, customer_id=customer_id,
                       message="No customer with this ID was found in the customer database."), 404
    return jsonify(out)


@app.get("/api/samples")
def api_samples():
    lo, hi = model.meta["band_cutoffs"]
    rng = np.random.RandomState(7)
    picks = []
    for mask, n in ((_PROBS >= hi, 3), ((_PROBS >= lo) & (_PROBS < hi), 2), (_PROBS < lo, 3)):
        pool = _PROBS[mask].index.values
        picks += [int(i) for i in rng.choice(pool, n, replace=False)]
    return jsonify(ids=picks)


@app.post("/api/predict")
def api_predict():
    """Score customer records sent as JSON (for systems that do not use the customer database)."""
    payload = request.get_json(force=True, silent=True)
    records = payload.get("customers") if isinstance(payload, dict) else payload
    if isinstance(records, dict):
        records = [records]
    if not isinstance(records, list) or not records:
        return jsonify(error="send a customer object or a non-empty list of customers"), 400
    return jsonify(predictions=model.predict(pd.DataFrame(records)).to_dict("records"))


@app.get("/health")
def health():
    m = model.meta
    return jsonify(status="ok", model=m["model_name"], test_auc=m["test_metrics"]["auc"], customers=len(_PROBS))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

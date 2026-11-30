"""Two measurements reported in Sections 5.5 and 5.6.

R1, the clean-input baseline (Section 5.6, Table 7).
    How much do top-k SHAP explanations differ with NO churn at all, purely
    from refitting the detector with a different seed, or from swapping the
    Random Forest for Extra Trees?  This is the floor the churn-induced drop
    has to beat.

R2, the stable-alert subset (Section 5.5, Table 5).
    Restrict the stability measurement to the sessions flagged BOTH before and
    after churn, where the alert decision is unchanged.  Any drop in Jaccard
    there is "same alert, different reason" in its pure form.
"""
import json, os, pickle, sys, time
import numpy as np
# Paths. XLOG points at the directory holding xlog.py; ARTIFACTS at the
# pickles cached by hdfs/xlog_hdfs_pipeline.ipynb. Override via environment.
XLOG = os.environ.get("XLOG_SRC", os.path.dirname(os.path.abspath(__file__)))
A = os.environ.get("XLOG_ARTIFACTS", "artifacts")
OUT = os.environ.get("XLOG_OUT", "results")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, XLOG)
import xlog, shap
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

os.makedirs(OUT, exist_ok=True)

F = pickle.load(open(f"{A}/features_full.pkl", "rb"))
X_tr, X_te, y_tr, y_te = F["X_tr"], F["X_te"], F["y_tr"], F["y_te"]
names, vec, test_seq = F["feat_names"], F["vec"], F["test_seq"]
_, RF = pickle.load(open(f"{A}/table1_full.pkl", "rb"))

RATES = [0.05, 0.10, 0.15, 0.20]
SEEDS = [0, 1, 2]
T0 = time.time()


def log(*a):
    print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)


def shap_pos(ex, X):
    sv = np.asarray(ex.shap_values(X, check_additivity=False))
    return sv[:, :, 1] if sv.ndim == 3 else sv


def topk(S, k):
    return xlog.topk_shap_features(S, names, k)


def jac(S0, S1, k):
    return xlog.explanation_stability(topk(S0, k), topk(S1, k))[0]


def jac_rows(S0, S1, k, mask):
    """Per-session Jaccard, averaged over the rows selected by `mask`."""
    T0_, T1_ = topk(S0, k), topk(S1, k)
    vals = [len(a & b) / len(a | b) for a, b, m in zip(T0_, T1_, mask) if m]
    return float(np.mean(vals)), int(sum(mask))


def features(seqs):
    X, _, _ = xlog.build_features(seqs, vectorizer=vec, with_entropy=True)
    return X


def save(name, obj):
    json.dump(obj, open(f"{OUT}/{name}.json", "w"), indent=1)
    log("saved", name)


which = sys.argv[1:] or ["R1", "R2"]

# Reference population: the sessions the shipped RF flags on clean input.
flag = np.where(RF.predict(X_te) == 1)[0]
exRF = shap.TreeExplainer(RF)
S_ref = shap_pos(exRF, X_te[flag])
log("reference RF flagged", len(flag))

# ------------------------------------------------------------------ R1
if "R1" in which:
    rows = []
    # (a) seed-to-seed variability of the Random Forest, clean input
    models, S = {}, {}
    for s in SEEDS:
        t = time.time()
        m = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=s,
                                   class_weight="balanced_subsample").fit(X_tr, y_tr)
        models[f"RF{s}"] = m
        S[f"RF{s}"] = shap_pos(shap.TreeExplainer(m), X_te[flag])
        log("R1 fit RF seed", s, round(time.time() - t), "s")
    # (b) a different tree ensemble, clean input
    t = time.time()
    et = ExtraTreesClassifier(n_estimators=100, n_jobs=-1, random_state=0,
                              class_weight="balanced_subsample").fit(X_tr, y_tr)
    models["ET0"] = et
    S["ET0"] = shap_pos(shap.TreeExplainer(et), X_te[flag])
    log("R1 fit ET", round(time.time() - t), "s")

    pairs = [("RF0", "RF1"), ("RF0", "RF2"), ("RF1", "RF2"), ("RF0", "ET0")]
    for a, b in pairs:
        r = {"pair": f"{a} vs {b}",
             "agreement": float((models[a].predict(X_te[flag]) ==
                                 models[b].predict(X_te[flag])).mean())}
        for k in (3, 5, 10):
            r[f"jac{k}"] = jac(S[a], S[b], k)
        rows.append(r)
        log("R1", r)
    save("R1_clean_baseline", {"n_sessions": int(len(flag)), "rows": rows})

# ------------------------------------------------------------------ R2
if "R2" in which:
    rows = []
    for r in RATES:
        for s in SEEDS:
            Xn = features(xlog.inject_oov(test_seq, r, seed=s))
            keep = RF.predict(Xn[flag]) == 1          # alert decision unchanged
            S1 = shap_pos(exRF, Xn[flag])
            row = {"rate": r, "seed": s,
                   "retention": float(keep.mean()),
                   "n_stable": int(keep.sum())}
            for k in (3, 5, 10):
                row[f"jac{k}_all"] = jac(S_ref, S1, k)
                row[f"jac{k}_stable"], _ = jac_rows(S_ref, S1, k, keep)
            rows.append(row)
            log("R2", r, s, {k: round(v, 4) for k, v in row.items()
                             if isinstance(v, float)})
    save("R2_stable_alert_subset", rows)

log("DONE", which)

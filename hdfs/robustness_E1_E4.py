"""Threat-to-validity experiments for X-Log, run from the cached Kaggle artifacts.

E1  metric sensitivity      : event-level churn, RF, Jaccard@{3,5,10} + Spearman
E2  template-level churn    : remove ALL occurrences of k templates, RF
E3  second model            : Extra Trees, event-level churn
E4  model-seed robustness   : Table 5 (feature variants) with 3 model seeds

Every experiment writes its own JSON as soon as it finishes, so a crash
loses only the experiment in progress.
"""
import json, os, pickle, sys, time
import numpy as np
sys.path.insert(0, ".")
import xlog, shap
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

OUT = "threat_results"; os.makedirs(OUT, exist_ok=True)
A = "res/artifacts"
F = pickle.load(open(f"{A}/features_full.pkl", "rb"))
X_tr, X_te = F["X_tr"], F["X_te"]
y_tr, y_te = F["y_tr"], F["y_te"]
names, vec, test_seq = F["feat_names"], F["vec"], F["test_seq"]
_, RF = pickle.load(open(f"{A}/table1_full.pkl", "rb"))
RATES = [0.05, 0.10, 0.15, 0.20]
SEEDS = [0, 1, 2]
ENT = names.index("entropy::transition")
EXTRA = [i for i, n in enumerate(names) if n.startswith(("entropy::", "shape::"))]
TFIDF = [i for i in range(len(names)) if i not in EXTRA]
T0 = time.time()


def log(*a):
    print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)


def shap_pos(explainer, X):
    sv = np.asarray(explainer.shap_values(X, check_additivity=False))
    return sv[:, :, 1] if sv.ndim == 3 else sv


def topk(S, k):
    return xlog.topk_shap_features(S, names, k)


def jaccard(S0, S1, k):
    return xlog.explanation_stability(topk(S0, k), topk(S1, k))[0]


def spearman_rows(S0, S1):
    """Mean per-session Spearman correlation of |SHAP| attribution vectors."""
    def ranks(M):
        return np.argsort(np.argsort(-np.abs(M), axis=1), axis=1).astype(float)
    r0, r1 = ranks(S0), ranks(S1)
    r0 -= r0.mean(1, keepdims=True); r1 -= r1.mean(1, keepdims=True)
    num = (r0 * r1).sum(1)
    den = np.sqrt((r0 ** 2).sum(1) * (r1 ** 2).sum(1))
    return float(np.mean(num / den))


def features(seqs):
    X, _, _ = xlog.build_features(seqs, vectorizer=vec, with_entropy=True)
    return X


def save(name, obj):
    with open(f"{OUT}/{name}.json", "w") as f:
        json.dump(obj, f, indent=1)
    log("saved", name)


which = sys.argv[1:] or ["E1", "E2", "E4", "E3"]

# ---------------------------------------------------------------- shared RF
exRF = shap.TreeExplainer(RF)
flagRF = np.where(RF.predict(X_te) == 1)[0]
S0_RF = shap_pos(exRF, X_te[flagRF])
log("RF flagged", len(flagRF))

# ---------------------------------------------------------------- E1
if "E1" in which:
    rows = []
    for r in RATES:
        for s in SEEDS:
            Xn = features(xlog.inject_oov(test_seq, r, seed=s))
            S1 = shap_pos(exRF, Xn[flagRF])
            rows.append({"rate": r, "seed": s,
                         "jac3": jaccard(S0_RF, S1, 3), "jac5": jaccard(S0_RF, S1, 5),
                         "jac10": jaccard(S0_RF, S1, 10),
                         "spearman": spearman_rows(S0_RF, S1),
                         "retention": float((RF.predict(Xn[flagRF]) == 1).mean())})
            log("E1", r, s, {k: round(v, 4) for k, v in rows[-1].items() if k not in ("rate", "seed")})
    save("E1_metric_sensitivity", rows)

# ---------------------------------------------------------------- E2
if "E2" in which:
    present = sorted({e for s in test_seq for e in s})
    n_events = sum(len(s) for s in test_seq)
    rows = []
    rng = np.random.default_rng(2026)
    for k in [1, 2, 3, 5]:
        for draw in range(10):
            drop = set(rng.choice(present, size=k, replace=False).tolist())
            seqs = [["E_OOV" if e in drop else e for e in s] for s in test_seq]
            masked = sum(e in drop for s in test_seq for e in s) / n_events
            Xn = features(seqs)
            m = xlog.evaluate(y_te, RF.predict(Xn), RF.predict_proba(Xn)[:, 1])
            S1 = shap_pos(exRF, Xn[flagRF])
            rows.append({"k": k, "draw": draw, "templates": sorted(drop),
                         "masked_frac": masked,
                         "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
                         "retention": float((RF.predict(Xn[flagRF]) == 1).mean()),
                         "jac5": jaccard(S0_RF, S1, 5), "spearman": spearman_rows(S0_RF, S1)})
            log("E2", k, draw, sorted(drop), "masked", round(masked, 3),
                "F1", round(m["f1"], 4), "ret", round(rows[-1]["retention"], 4),
                "jac5", round(rows[-1]["jac5"], 4))
    save("E2_template_churn", {"present_templates": present, "n_test_events": n_events, "rows": rows})

# ---------------------------------------------------------------- E4
if "E4" in which:
    variants = {"TF-IDF only": TFIDF, "TF-IDF + entropy": TFIDF + [ENT],
                "TF-IDF + entropy + shape": list(range(len(names)))}
    noisy_X = {(r, s): features(xlog.inject_oov(test_seq, r, seed=s))
               for r in [0.0] + RATES for s in SEEDS}
    rows = []
    for vname, idx in variants.items():
        for ms in SEEDS:
            m = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=ms,
                                       class_weight="balanced_subsample").fit(X_tr[:, idx], y_tr)
            for (r, s), Xn in noisy_X.items():
                e = xlog.evaluate(y_te, m.predict(Xn[:, idx]), m.predict_proba(Xn[:, idx])[:, 1])
                rows.append({"variant": vname, "model_seed": ms, "rate": r, "noise_seed": s,
                             "f1": e["f1"], "precision": e["precision"], "recall": e["recall"]})
            log("E4", vname, "model seed", ms, "done")
            del m
    save("E4_variant_seeds", rows)

# ---------------------------------------------------------------- E3
if "E3" in which:
    t = time.time()
    ET = ExtraTreesClassifier(n_estimators=100, n_jobs=-1, random_state=0,
                              class_weight="balanced_subsample").fit(X_tr, y_tr)
    log("ET fit s", round(time.time() - t))
    clean = xlog.evaluate(y_te, ET.predict(X_te), ET.predict_proba(X_te)[:, 1])
    log("ET clean", {k: round(v, 4) for k, v in clean.items() if isinstance(v, float)})
    exET = shap.TreeExplainer(ET)
    flagET = np.where(ET.predict(X_te) == 1)[0]
    t = time.time(); S0_ET = shap_pos(exET, X_te[flagET]); log("ET shap s", round(time.time() - t), "flagged", len(flagET))
    rows = []
    for r in RATES:
        for s in SEEDS:
            Xn = features(xlog.inject_oov(test_seq, r, seed=s))
            e = xlog.evaluate(y_te, ET.predict(Xn), ET.predict_proba(Xn)[:, 1])
            S1 = shap_pos(exET, Xn[flagET])
            rows.append({"rate": r, "seed": s, "f1": e["f1"], "precision": e["precision"],
                         "recall": e["recall"],
                         "retention": float((ET.predict(Xn[flagET]) == 1).mean()),
                         "jac5": jaccard(S0_ET, S1, 5), "spearman": spearman_rows(S0_ET, S1)})
            log("E3", r, s, {k: round(v, 4) for k, v in rows[-1].items() if k not in ("rate", "seed")})
    save("E3_extra_trees", {"clean": clean, "n_flagged": int(len(flagET)), "rows": rows})

log("ALL DONE", which)

"""Full BGL replication, run locally from the Kaggle-parsed sessions.

Mirrors the HDFS protocol exactly: same features, same chronological split,
same OOV churn model, same top-k Jaccard stability metric, same flagged and
stable-alert populations, same clean-input baseline.

The only BGL-specific departure is min_samples_leaf=10 on the tree ensembles.
Unconstrained trees on BGL's 319-dimensional, 26%-anomalous training set grow
to tens of thousands of nodes, which makes TreeSHAP intractable; the
constraint cuts the trees to ~360 nodes and *improves* F1 (0.8776 vs 0.8620,
mean over three seeds).
"""
import pickle, time, math, json, os
import numpy as np, pandas as pd
from collections import Counter, defaultdict
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
import shap

# Paths. PARSED is the pickle produced by the parsing cells of
# bgl/bgl_parsing_kaggle.ipynb; CACHE holds the derived feature matrices.
# Override either with an environment variable.
PARSED = os.environ.get("XLOG_BGL_PARSED", "bgl_parsed.pkl")
CACHE = os.environ.get("XLOG_CACHE", "cache")
os.makedirs(CACHE, exist_ok=True)
B = CACHE
OUT = os.environ.get("XLOG_OUT", "results")
os.makedirs(OUT, exist_ok=True)
SEEDS = [0, 1, 2]
RATES = [0.05, 0.10, 0.15, 0.20]
MSL = 10
SHAP_MAX = 3000
T0 = time.time()


def tick(m):
    print(f"[{time.time()-T0:6.0f}s] {m}", flush=True)


def save(n, o):
    json.dump(o, open(f"{OUT}/{n}.json", "w"), indent=1)
    tick(f"saved {n}")


X_tr = np.load(f"{B}/X_tr.npy"); X_te = np.load(f"{B}/X_te.npy")
y_tr = np.load(f"{B}/y_tr.npy"); y_te = np.load(f"{B}/y_te.npy")
VEC, NAMES, test_seq = pickle.load(open(f"{B}/vec.pkl", "rb"))
_, TEMPLATES = pickle.load(open(PARSED, "rb"))
tick(f"X_tr {X_tr.shape} X_te {X_te.shape} anom tr {y_tr.mean():.4f} te {y_te.mean():.4f}")


def transition_entropy(seq):
    if len(seq) < 2: return 0.0
    trans = defaultdict(Counter)
    for a, b in zip(seq[:-1], seq[1:]): trans[a][b] += 1
    total = len(seq) - 1; h = 0.0
    for _, nxt in trans.items():
        n_s = sum(nxt.values())
        h += (n_s/total) * (-sum((c/n_s)*math.log2(c/n_s) for c in nxt.values()))
    return float(h)


def features(seqs):
    Xt = VEC.transform([" ".join(s) for s in seqs])
    X = Xt.toarray().astype(np.float32)
    extra = []
    for s in seqs:
        n = len(s); u = len(set(s))
        extra.append([transition_entropy(s), math.log1p(n), float(u),
                      (1.0 - u/n) if n else 0.0])
    return np.hstack([X, np.asarray(extra, dtype=np.float32)])


def inject_oov(seqs, rate, seed=0, tok="E_OOV"):
    if rate <= 0: return [list(s) for s in seqs]
    rng = np.random.default_rng(seed); out = []
    for s in seqs:
        s2 = list(s); k = int(round(len(s2)*rate))
        if k:
            for i in rng.choice(len(s2), size=k, replace=False): s2[i] = tok
        out.append(s2)
    return out


def topk(S, k):
    sv = np.abs(np.asarray(S)); k = min(k, sv.shape[1])
    return [set(r) for r in np.argpartition(-sv, kth=k-1, axis=1)[:, :k]]


def jac(A, B_, mask=None):
    v = [len(a & b)/len(a | b) if (a | b) else 1.0 for a, b in zip(A, B_)]
    if mask is not None: v = [x for x, m in zip(v, mask) if m]
    return float(np.mean(v)) if v else float("nan")


def ev(yt, yp, sc=None):
    o = {"precision": float(precision_score(yt, yp, zero_division=0)),
         "recall": float(recall_score(yt, yp, zero_division=0)),
         "f1": float(f1_score(yt, yp, zero_division=0))}
    if sc is not None: o["roc_auc"] = float(roc_auc_score(yt, sc))
    return o


def shap_pos(ex, X):
    sv = np.asarray(ex.shap_values(X, check_additivity=False))
    return sv[:, :, 1] if sv.ndim == 3 else sv


def mk(kind, seed):
    C = RandomForestClassifier if kind == "RF" else ExtraTreesClassifier
    n = 200 if kind == "RF" else 100
    return C(n_estimators=n, n_jobs=-1, random_state=seed, min_samples_leaf=MSL,
             class_weight="balanced_subsample").fit(X_tr, y_tr)


# ---------------------------------------------------------------- detection
rows = []
RF = ET = None
for kind in ("RF", "ET"):
    for sd in SEEDS:
        t = time.time(); m = mk(kind, sd)
        r = ev(y_te, m.predict(X_te), m.predict_proba(X_te)[:, 1])
        r.update(model=kind, seed=sd, train_seconds=round(time.time()-t, 1))
        rows.append(r)
        if kind == "RF": RF = m
        else: ET = m
        tick(f"{kind} seed {sd} F1 {r['f1']:.4f} P {r['precision']:.4f} R {r['recall']:.4f}")
save("bgl_detection_msl", rows)

# ---------------------------------------------------------------- reference
rng = np.random.default_rng(0)
flag_all = np.where(RF.predict(X_te) == 1)[0]
flag = np.sort(rng.choice(flag_all, size=SHAP_MAX, replace=False)) \
    if len(flag_all) > SHAP_MAX else flag_all
tick(f"flagged {len(flag_all):,}, SHAP on {len(flag):,}")
exRF = shap.TreeExplainer(RF)
S_ref = shap_pos(exRF, X_te[flag])
T_ref = {k: topk(S_ref, k) for k in (3, 5, 10)}
tick("reference SHAP done")

# ---------------------------------------------------------------- churn, RF
churn = []
for r in RATES:
    for sd in SEEDS:
        Xn = features(inject_oov(test_seq, r, seed=sd))
        det = ev(y_te, RF.predict(Xn), RF.predict_proba(Xn)[:, 1])
        keep = RF.predict(Xn[flag]) == 1
        S1 = shap_pos(exRF, Xn[flag])
        row = {"rate": r, "seed": sd, **det,
               "retention": float(keep.mean()), "n_stable": int(keep.sum())}
        for k in (3, 5, 10):
            T1 = topk(S1, k)
            row[f"jac{k}_all"] = jac(T_ref[k], T1)
            row[f"jac{k}_stable"] = jac(T_ref[k], T1, mask=keep)
        churn.append(row)
        tick(f"churn {r} s{sd} F1 {row['f1']:.4f} ret {row['retention']:.4f} "
             f"jac5 {row['jac5_all']:.4f} stable {row['jac5_stable']:.4f}")
        del Xn, S1
save("bgl_churn_stability", churn)

# ---------------------------------------------------------- clean baseline
base, S_by = [], {}
for sd in SEEDS:
    m = mk("RF", sd)
    S_by[f"RF{sd}"] = shap_pos(shap.TreeExplainer(m), X_te[flag])
    S_by[f"p_RF{sd}"] = m.predict(X_te[flag])
    tick(f"baseline RF {sd}")
S_by["ET0"] = shap_pos(shap.TreeExplainer(ET), X_te[flag])
S_by["p_ET0"] = ET.predict(X_te[flag])
for a, b in [("RF0", "RF1"), ("RF0", "RF2"), ("RF1", "RF2"), ("RF0", "ET0")]:
    row = {"pair": f"{a} vs {b}",
           "agreement": float((S_by[f"p_{a}"] == S_by[f"p_{b}"]).mean())}
    for k in (3, 5, 10):
        row[f"jac{k}"] = jac(topk(S_by[a], k), topk(S_by[b], k))
    base.append(row); tick(str(row))
save("bgl_clean_baseline", {"n_sessions": int(len(flag)), "rows": base})
del S_by

# ---------------------------------------------------------------- churn, ET
flagET_all = np.where(ET.predict(X_te) == 1)[0]
flagET = np.sort(rng.choice(flagET_all, size=SHAP_MAX, replace=False)) \
    if len(flagET_all) > SHAP_MAX else flagET_all
exET = shap.TreeExplainer(ET)
S_refET = shap_pos(exET, X_te[flagET])
T_refET = {k: topk(S_refET, k) for k in (3, 5, 10)}
et_rows = []
for r in RATES:
    for sd in SEEDS:
        Xn = features(inject_oov(test_seq, r, seed=sd))
        det = ev(y_te, ET.predict(Xn), ET.predict_proba(Xn)[:, 1])
        keep = ET.predict(Xn[flagET]) == 1
        S1 = shap_pos(exET, Xn[flagET])
        row = {"rate": r, "seed": sd, **det,
               "retention": float(keep.mean()), "n_stable": int(keep.sum())}
        for k in (3, 5, 10):
            T1 = topk(S1, k)
            row[f"jac{k}_all"] = jac(T_refET[k], T1)
            row[f"jac{k}_stable"] = jac(T_refET[k], T1, mask=keep)
        et_rows.append(row)
        tick(f"ET churn {r} s{sd} F1 {row['f1']:.4f} ret {row['retention']:.4f} "
             f"jac5 {row['jac5_all']:.4f}")
        del Xn, S1
save("bgl_extratrees_churn", et_rows)

# ------------------------------------------------------------ global SHAP
mabs = np.abs(S_ref).mean(0)
idx = np.argsort(-mabs)[:20]
top = [{"rank": int(i+1), "feature": NAMES[j], "mean_abs_shap": float(mabs[j]),
        "template": TEMPLATES.get(NAMES[j].replace("tfidf::", ""), NAMES[j])}
       for i, j in enumerate(idx)]
save("bgl_shap_global", top)
for t in top[:12]:
    print(f"  {t['rank']:2d}. {t['mean_abs_shap']:.4f}  {t['template'][:85]}")
tick("ALL DONE")

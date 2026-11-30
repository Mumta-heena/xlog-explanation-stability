import pickle, time, math, json, sys, os
import numpy as np, pandas as pd
from collections import Counter, defaultdict
from sklearn.ensemble import RandomForestClassifier
import shap

T0 = time.time()
def tick(m): print(f"[{time.time()-T0:6.0f}s] {m}", flush=True)

# Paths. PARSED is the pickle produced by the parsing cells of
# bgl/bgl_parsing_kaggle.ipynb; CACHE holds the derived feature matrices.
# Override either with an environment variable.
PARSED = os.environ.get("XLOG_BGL_PARSED", "bgl_parsed.pkl")
CACHE = os.environ.get("XLOG_CACHE", "cache")
os.makedirs(CACHE, exist_ok=True)

sessions, TEMPLATES = pickle.load(open(PARSED, "rb"))
tick(f"loaded {len(sessions):,} sessions, {len(TEMPLATES)} templates")

def transition_entropy(seq):
    if len(seq) < 2: return 0.0
    trans = defaultdict(Counter)
    for a, b in zip(seq[:-1], seq[1:]): trans[a][b] += 1
    total = len(seq) - 1; h = 0.0
    for _, nxt in trans.items():
        n_s = sum(nxt.values())
        h += (n_s / total) * (-sum((c/n_s)*math.log2(c/n_s) for c in nxt.values()))
    return float(h)

def build_features(seqs, vectorizer=None):
    from sklearn.feature_extraction.text import TfidfVectorizer
    docs = [" ".join(s) for s in seqs]
    if vectorizer is None:
        vectorizer = TfidfVectorizer(token_pattern=r"\S+", lowercase=False)
        Xt = vectorizer.fit_transform(docs)
    else:
        Xt = vectorizer.transform(docs)
    names = [f"tfidf::{t}" for t in vectorizer.get_feature_names_out()]
    X = Xt.toarray().astype(np.float32)
    extra = []
    for s in seqs:
        n = len(s); u = len(set(s))
        extra.append([transition_entropy(s), math.log1p(n), float(u),
                      (1.0 - u/n) if n else 0.0])
    X = np.hstack([X, np.asarray(extra, dtype=np.float32)])
    return X, vectorizer, names + ["entropy::transition", "shape::len_log",
                                   "shape::n_unique", "shape::repeat_ratio"]

s = sessions.sort_values("FirstTime", kind="mergesort").reset_index(drop=True)
cut = int(len(s) * 0.8)
tr, te = s.iloc[:cut], s.iloc[cut:]
train_seq, test_seq = list(tr["Seq"]), list(te["Seq"])
y_tr, y_te = tr["y"].to_numpy(), te["y"].to_numpy()
X_tr, VEC, NAMES = build_features(train_seq)
X_te, _, _ = build_features(test_seq, VEC)
tick(f"features X_tr {X_tr.shape} X_te {X_te.shape}")
np.save(f"{CACHE}/X_tr.npy", X_tr); np.save(f"{CACHE}/X_te.npy", X_te)
np.save(f"{CACHE}/y_tr.npy", y_tr); np.save(f"{CACHE}/y_te.npy", y_te)
pickle.dump((VEC, NAMES, test_seq), open(f"{CACHE}/vec.pkl", "wb"), protocol=4)
tick("cached features")

for msl in (10, 25):
    t = time.time()
    m = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0,
                               min_samples_leaf=msl,
                               class_weight="balanced_subsample").fit(X_tr, y_tr)
    fit = time.time() - t
    from sklearn.metrics import f1_score, precision_score, recall_score
    pr = m.predict(X_te)
    nodes = sum(e.tree_.node_count for e in m.estimators_) / len(m.estimators_)
    t = time.time()
    _ = shap.TreeExplainer(m).shap_values(X_te[:200], check_additivity=False)
    sp = time.time() - t
    tick(f"msl={msl}: fit {fit:.0f}s  F1 {f1_score(y_te,pr):.4f} "
         f"P {precision_score(y_te,pr):.4f} R {recall_score(y_te,pr):.4f}  "
         f"avg nodes/tree {nodes:.0f}  SHAP {sp:.1f}s/200 "
         f"=> {sp*5/60:.1f} min per 1000")

"""Find the worked before/after example reported in Section 5.5.

We want one session an operator would see identically on both sides -- still
flagged after churn -- but whose top-5 attributed templates have changed.
"""
import pickle, sys, json, os
import numpy as np
# Paths. XLOG points at the directory holding xlog.py; ARTIFACTS at the
# pickles cached by hdfs/xlog_hdfs_pipeline.ipynb. Override via environment.
XLOG = os.environ.get("XLOG_SRC", os.path.dirname(os.path.abspath(__file__)))
A = os.environ.get("XLOG_ARTIFACTS", "artifacts")
OUT = os.environ.get("XLOG_OUT", "results")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, XLOG)
import xlog, shap

F = pickle.load(open(f"{A}/features_full.pkl", "rb"))
X_te, y_te = F["X_te"], F["y_te"]
names, vec, test_seq = F["feat_names"], F["vec"], F["test_seq"]
_, RF = pickle.load(open(f"{A}/table1_full.pkl", "rb"))
P = pickle.load(open(f"{A}/parsed_full.pkl", "rb"))
TPL = P[1]
print("templates:", len(TPL))

flag = np.where(RF.predict(X_te) == 1)[0]
ex = shap.TreeExplainer(RF)


def pos(sv):
    sv = np.asarray(sv)
    return sv[:, :, 1] if sv.ndim == 3 else sv


S0 = pos(ex.shap_values(X_te[flag], check_additivity=False))
Xn, _, _ = xlog.build_features(xlog.inject_oov(test_seq, 0.20, seed=0),
                               vectorizer=vec, with_entropy=True)
keep = RF.predict(Xn[flag]) == 1
S1 = pos(ex.shap_values(Xn[flag], check_additivity=False))

T0 = xlog.topk_shap_features(S0, names, 5)
T1 = xlog.topk_shap_features(S1, names, 5)
jac = np.array([len(a & b) / len(a | b) for a, b in zip(T0, T1)])

# anomalous, still flagged, explanation changed by exactly two of five
cand = [i for i in range(len(flag))
        if keep[i] and y_te[flag[i]] == 1 and abs(jac[i] - 3 / 7) < 1e-9]
print("candidates with 3/7 Jaccard (2 of 5 swapped):", len(cand))
if not cand:
    cand = [i for i in range(len(flag)) if keep[i] and y_te[flag[i]] == 1
            and jac[i] < 0.7]
    print("fallback candidates:", len(cand))

# prefer one whose session is of typical length
lens = [len(test_seq[flag[i]]) for i in cand]
pick = cand[int(np.argsort([abs(l - 19) for l in lens])[0])]
gi = flag[pick]
print(f"\npicked flagged index {pick}, test session {gi}, "
      f"length {len(test_seq[gi])}, jaccard {jac[pick]:.4f}")


def show(S, T, tag):
    order = sorted(T, key=lambda j: -abs(S[pick][j]))
    print(f"\n--- {tag}")
    for r, j in enumerate(order, 1):
        nm = names[j]
        t = TPL.get(nm.replace("tfidf::", ""), "") if TPL else ""
        print(f" {r}. {abs(S[pick][j]):.4f}  {nm}  | {t[:80]}")
    return order


o0 = show(S0, T0[pick], "clean input")
o1 = show(S1, T1[pick], "after 20% OOV churn")
print("\nkept :", sorted(T0[pick] & T1[pick]))
print("lost :", sorted(T0[pick] - T1[pick]))
print("new  :", sorted(T1[pick] - T0[pick]))

out = {"flagged_index": int(pick), "test_index": int(gi),
       "session_length": int(len(test_seq[gi])), "jaccard5": float(jac[pick]),
       "label": int(y_te[gi]), "still_flagged": bool(keep[pick]),
       "clean": [{"rank": r, "feature": names[j],
                  "abs_shap": float(abs(S0[pick][j])),
                  "template": (TPL.get(names[j].replace("tfidf::", ""), "")
                               if TPL else "")}
                 for r, j in enumerate(o0, 1)],
       "churned": [{"rank": r, "feature": names[j],
                    "abs_shap": float(abs(S1[pick][j])),
                    "template": (TPL.get(names[j].replace("tfidf::", ""), "")
                                 if TPL else "")}
                   for r, j in enumerate(o1, 1)]}
json.dump(out, open(f"{OUT}/case_study.json", "w"), indent=1)
print("\nsaved case_study.json")

"""
X-Log core pipeline.
Stage 1 parsing/sessionization, Stage 2 hybrid features (TF-IDF + transition entropy),
Stage 4 helpers (OOV noise injection, SHAP explanation-stability metric).
"""
import os, re, json, math, time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Stage 1: raw log -> structured
# ----------------------------------------------------------------------------
HDFS_LINE_RE = re.compile(
    r"^(?P<Date>\d{6})\s+(?P<Time>\d{6})\s+(?P<Pid>\d+)\s+(?P<Level>[A-Z]+)\s+"
    r"(?P<Component>[^:]+):\s+(?P<Content>.*)$"
)
BLK_RE = re.compile(r"(blk_-?\d+)")


def read_raw_hdfs(path, limit=None):
    """Parse HDFS.log lines into a DataFrame. Unmatched lines are dropped (counted)."""
    rows, bad = [], 0
    with open(path, "r", errors="ignore") as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            m = HDFS_LINE_RE.match(line.rstrip("\n"))
            if not m:
                bad += 1
                continue
            d = m.groupdict()
            d["LineId"] = i
            rows.append(d)
    df = pd.DataFrame(rows)
    print(f"[read_raw_hdfs] parsed={len(df):,} unmatched={bad:,}")
    return df


def to_datetime_col(df):
    """081109 + 203615 -> pandas datetime (used for the chronological split)."""
    return pd.to_datetime(df["Date"] + df["Time"], format="%y%m%d%H%M%S", errors="coerce")


def drain_parse(contents, sim_th=0.4, depth=4, max_children=100, verbose_every=500_000):
    """Run Drain3 over an iterable of log message contents.

    Returns (event_ids: np.ndarray[str], templates: dict[str,str]).
    Masking is applied to HDFS-specific variables (block ids, ip:port, numbers).
    """
    from drain3 import TemplateMiner
    from drain3.template_miner_config import TemplateMinerConfig

    cfg = TemplateMinerConfig()
    cfg.drain_sim_th = sim_th
    cfg.drain_depth = depth
    cfg.drain_max_children = max_children
    cfg.drain_max_clusters = None
    cfg.masking_instructions = []
    cfg.profiling_enabled = False
    tm = TemplateMiner(config=cfg)

    # Mask dynamic variables before Drain sees them (standard loghub HDFS practice).
    masks = [
        (re.compile(r"blk_-?\d+"), "<BLK>"),
        (re.compile(r"/?\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(:\d+)?"), "<IP>"),
        (re.compile(r"\b\d+\b"), "<NUM>"),
    ]

    event_ids = []
    t0 = time.time()
    for i, c in enumerate(contents):
        s = c
        for rgx, tok in masks:
            s = rgx.sub(tok, s)
        r = tm.add_log_message(s)
        event_ids.append(f"E{r['cluster_id']}")
        if verbose_every and i and i % verbose_every == 0:
            print(f"  [drain] {i:,} lines, {len(tm.drain.clusters)} templates, {time.time()-t0:.0f}s")
    templates = {f"E{c.cluster_id}": c.get_template() for c in tm.drain.clusters}
    print(f"[drain_parse] {len(event_ids):,} lines -> {len(templates)} templates "
          f"in {time.time()-t0:.0f}s")
    return np.asarray(event_ids), templates


def stream_parse_sessions(path, sim_th=0.4, depth=4, max_children=100,
                          limit=None, report_every=1_000_000):
    """One-pass parse of the FULL HDFS.log: regex -> mask -> Drain -> block session.

    This is the function to use on the 11.2M-line file. It never materialises the
    raw log as a DataFrame (which would cost >10 GB on Kaggle); it holds only the
    per-block event sequences, which is ~a few hundred MB.

    Returns (sessions_df, templates, stats).
    """
    from drain3 import TemplateMiner
    from drain3.template_miner_config import TemplateMinerConfig

    cfg = TemplateMinerConfig()
    cfg.drain_sim_th = sim_th
    cfg.drain_depth = depth
    cfg.drain_max_children = max_children
    cfg.drain_max_clusters = None
    cfg.masking_instructions = []
    cfg.profiling_enabled = False
    tm = TemplateMiner(config=cfg)

    mask_blk = re.compile(r"blk_-?\d+")
    mask_ip = re.compile(r"/?\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(:\d+)?")
    mask_num = re.compile(r"\b\d+\b")

    seqs = defaultdict(list)
    firsts, lasts = {}, {}
    n, bad, noblk = 0, 0, 0
    t0 = time.time()
    intern = {}

    with open(path, "r", errors="ignore") as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            m = HDFS_LINE_RE.match(line.rstrip("\n"))
            if not m:
                bad += 1
                continue
            n += 1
            content = m.group("Content")
            blks = BLK_RE.findall(content)
            if not blks:
                noblk += 1
                continue
            s = mask_num.sub("<NUM>", mask_ip.sub("<IP>", mask_blk.sub("<BLK>", content)))
            r = tm.add_log_message(s)
            cid = r["cluster_id"]
            eid = intern.get(cid)
            if eid is None:
                eid = intern[cid] = f"E{cid}"
            ts = m.group("Date") + m.group("Time")
            for b in set(blks):
                seqs[b].append(eid)
                if b not in firsts:
                    firsts[b] = ts
                lasts[b] = ts
            if report_every and n % report_every == 0:
                print(f"  [stream] {n:,} lines | {len(seqs):,} blocks | "
                      f"{len(tm.drain.clusters)} templates | {time.time()-t0:.0f}s")

    templates = {f"E{c.cluster_id}": c.get_template() for c in tm.drain.clusters}
    keys = list(seqs.keys())
    sessions = pd.DataFrame({
        "BlockId": keys,
        "EventSequence": [seqs[k] for k in keys],
        "FirstTime": pd.to_datetime([firsts[k] for k in keys],
                                    format="%y%m%d%H%M%S", errors="coerce"),
        "LastTime": pd.to_datetime([lasts[k] for k in keys],
                                   format="%y%m%d%H%M%S", errors="coerce"),
    })
    sessions["Length"] = sessions["EventSequence"].str.len()
    stats = {"lines_matched": n, "lines_unmatched": bad, "lines_without_block": noblk,
             "n_sessions": len(sessions), "n_templates": len(templates),
             "seconds": round(time.time() - t0, 1)}
    print(f"[stream_parse_sessions] {stats}")
    return sessions, templates, stats


def group_into_sessions(df, event_ids):
    """Group parsed events into HDFS Block_ID sessions, preserving event order.

    Returns DataFrame: BlockId, EventSequence (list[str]), FirstTime, LastTime, Length.
    """
    blocks = df["Content"].str.extract(BLK_RE, expand=False)
    ts = to_datetime_col(df)
    keep = blocks.notna()
    print(f"[group_into_sessions] lines with a block id: {keep.sum():,} / {len(df):,}")

    seqs = defaultdict(list)
    firsts, lasts = {}, {}
    for b, e, t in zip(blocks[keep].values, event_ids[keep.values], ts[keep].values):
        seqs[b].append(e)
        if b not in firsts:
            firsts[b] = t
        lasts[b] = t

    out = pd.DataFrame({
        "BlockId": list(seqs.keys()),
        "EventSequence": [seqs[b] for b in seqs],
        "FirstTime": [firsts[b] for b in seqs],
        "LastTime": [lasts[b] for b in seqs],
    })
    out["Length"] = out["EventSequence"].str.len()
    print(f"[group_into_sessions] {len(out):,} sessions")
    return out


def attach_labels(sessions, label_csv):
    """anomaly_label.csv has columns BlockId,Label with Normal/Anomaly."""
    lab = pd.read_csv(label_csv)
    lab.columns = [c.strip() for c in lab.columns]
    lab["y"] = (lab["Label"].str.strip().str.lower() == "anomaly").astype(int)
    merged = sessions.merge(lab[["BlockId", "y"]], on="BlockId", how="inner")
    print(f"[attach_labels] labelled sessions={len(merged):,} "
          f"anomaly_rate={merged['y'].mean():.4f}")
    return merged


# ----------------------------------------------------------------------------
# Stage 2: hybrid features
# ----------------------------------------------------------------------------
def transition_entropy(seq):
    """First-order Markov transition entropy rate (bits).

    For each state s, H(s) = -sum_t p(t|s) log2 p(t|s); the session score is the
    frequency-weighted mean of H(s) over the observed out-transitions.
    A session with < 2 events has no transition, so entropy = 0.0 by definition.
    """
    if len(seq) < 2:
        return 0.0
    trans = defaultdict(Counter)
    for a, b in zip(seq[:-1], seq[1:]):
        trans[a][b] += 1
    total = len(seq) - 1
    h = 0.0
    for s, nxt in trans.items():
        n_s = sum(nxt.values())
        h_s = -sum((c / n_s) * math.log2(c / n_s) for c in nxt.values())
        h += (n_s / total) * h_s
    return float(h)


def sequence_stats(seq):
    """Cheap companions to entropy: length, unique events, normalised repetition."""
    n = len(seq)
    u = len(set(seq))
    return n, u, (1.0 - u / n) if n else 0.0


def build_features(sequences, vectorizer=None, with_entropy=True):
    """TF-IDF over event-id 'documents' + appended entropy/shape columns.

    vectorizer=None fits a new one (training); otherwise the fitted one is
    re-used unchanged (held-out data) so no vocabulary leaks across the split.
    Returns (X: np.ndarray dense, vectorizer, feature_names).
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    docs = [" ".join(s) for s in sequences]
    if vectorizer is None:
        vectorizer = TfidfVectorizer(token_pattern=r"\S+", lowercase=False)
        Xt = vectorizer.fit_transform(docs)
    else:
        Xt = vectorizer.transform(docs)
    names = [f"tfidf::{t}" for t in vectorizer.get_feature_names_out()]
    X = Xt.toarray().astype(np.float32)

    if with_entropy:
        extra, extra_names = [], ["entropy::transition", "shape::len_log",
                                  "shape::n_unique", "shape::repeat_ratio"]
        for s in sequences:
            n, u, rep = sequence_stats(s)
            extra.append([transition_entropy(s), math.log1p(n), float(u), rep])
        X = np.hstack([X, np.asarray(extra, dtype=np.float32)])
        names = names + extra_names
    return X, vectorizer, names


def chronological_split(sessions, test_frac=0.2):
    """Sort sessions by first-seen timestamp; earliest 80% train, latest 20% test.

    Le & Zhang (ICSE'22) show random splits leak future information on HDFS
    session data, so every headline number in the paper must use this split.
    """
    s = sessions.sort_values("FirstTime", kind="mergesort").reset_index(drop=True)
    cut = int(len(s) * (1 - test_frac))
    tr, te = s.iloc[:cut].copy(), s.iloc[cut:].copy()
    print(f"[chronological_split] train={len(tr):,} (anom {tr['y'].mean():.4f}) "
          f"test={len(te):,} (anom {te['y'].mean():.4f})")
    return tr, te


# ----------------------------------------------------------------------------
# Stage 4: robustness + explanation stability
# ----------------------------------------------------------------------------
def inject_oov(sequences, rate, seed=0, oov_token="E_OOV"):
    """Simulate log churn: replace a fraction of events with an unseen template.

    The OOV token is absent from the fitted TF-IDF vocabulary, so it is silently
    dropped by transform() -- exactly the failure mode a closed-vocabulary model
    experiences after a deployment introduces new templates.
    """
    if rate <= 0:
        return [list(s) for s in sequences]
    rng = np.random.default_rng(seed)
    out = []
    for s in sequences:
        s2 = list(s)
        k = int(round(len(s2) * rate))
        if k:
            for i in rng.choice(len(s2), size=k, replace=False):
                s2[i] = oov_token
        out.append(s2)
    return out


def topk_shap_features(shap_values, feature_names, k=5):
    """Per-row indices of the k features with the largest |SHAP| contribution."""
    sv = np.abs(np.asarray(shap_values))
    k = min(k, sv.shape[1])
    idx = np.argpartition(-sv, kth=k - 1, axis=1)[:, :k]
    return [set(row) for row in idx]


def explanation_stability(sets_clean, sets_noisy):
    """Mean Jaccard overlap between clean and noisy top-k explanation sets.

    1.0 = the explanation a system administrator is shown is unchanged by churn;
    0.0 = the model tells a completely different root-cause story.
    """
    assert len(sets_clean) == len(sets_noisy)
    js = []
    for a, b in zip(sets_clean, sets_noisy):
        u = len(a | b)
        js.append(len(a & b) / u if u else 1.0)
    return float(np.mean(js)), float(np.std(js))


# ----------------------------------------------------------------------------
# Evaluation helpers
# ----------------------------------------------------------------------------
def evaluate(y_true, y_pred, scores=None):
    from sklearn.metrics import (precision_score, recall_score, f1_score,
                                 roc_auc_score, confusion_matrix)
    out = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out.update({"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})
    if scores is not None and len(set(y_true)) > 1:
        out["roc_auc"] = float(roc_auc_score(y_true, scores))
    return out


def inference_latency(model, X, n=2000, repeats=3):
    """Per-sequence inference latency in milliseconds (single-sample calls)."""
    Xs = X[:n]
    best = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        for i in range(len(Xs)):
            model.predict(Xs[i:i + 1])
        dt = (time.perf_counter() - t0) / len(Xs) * 1000.0
        best = dt if best is None else min(best, dt)
    return float(best)


# ----------------------------------------------------------------------------
# Results contract
# ----------------------------------------------------------------------------
def flatten_agg(df):
    """MultiIndex columns from .agg(['mean','std']) -> flat 'f1_mean' style columns."""
    out = df.copy()
    out.columns = ["_".join(str(x) for x in c if str(x)).strip("_")
                   if isinstance(c, tuple) else str(c) for c in out.columns]
    return out.reset_index()


def results_dirs(root="/kaggle/working/results"):
    for sub in ("metrics", "tables", "figures"):
        os.makedirs(f"{root}/{sub}", exist_ok=True)
    return root


def save_metric(root, name, payload, claim=""):
    """Every artifact records which paper claim it supports (teammate handoff)."""
    path = f"{root}/metrics/{name}.json"
    with open(path, "w") as f:
        json.dump({"claim": claim, "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "payload": payload}, f, indent=2, default=str)
    print(f"[saved] {path}")
    return path

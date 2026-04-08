"""
CGA_pipeline.py  —  Computational Governance Analytics Pipeline v1.0
======================================================================
Techno-Political Embeddedness in Educational AI:
A Computational Governance Analytics Pipeline for Cross-National
Industry-Education Integration

Authors : Tang Jinlong, Luan Xi, Li Yi, Li Wen
Affiliation: School of Digital Media, Geely University of China
Contact : timepassedby@gmail.com

Usage
-----
    python CGA_pipeline.py --corpus corpus.csv --output results/

Requirements
------------
    See requirements.txt. Install with:
        pip install -r requirements.txt

Outputs
-------
    results/lda_results.json
    results/gps_scores.csv
    results/classification_report.txt
    results/network_edges.csv
"""

import argparse, json, re, os, warnings
import pandas as pd
import numpy as np
from collections import Counter, defaultdict
import itertools
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# GPS LEXICONS v2  (state guidance / social coordination / market drive)
#
# Theoretical basis:
#   • Hall & Soskice (2001) Varieties of Capitalism  —  LME / CME distinction
#   • Lundvall (1992) National Innovation Systems    —  institutional complementarities
#   • TPETF (Tang et al., 2025)                      —  techno-political embeddedness
#
# Lexicon expansion rationale (v1→v2):
#   State guidance: added Chinese higher education governance discourse terms
#     (cultivation, regional, industrial, double, guided) following Xu (2025),
#     Bao et al. (2025), and institutional discourse theory (Grimmer & Stewart 2013)
#   Social coordination: added German VoC-specific terms (digitalization,
#     occupational, unions, centred, remuneration) following Krzywdzinski et al.
#     (2023), GOVET (2025), CEDEFOP (2025)
#   Market drive: added U.S. workforce policy terms (workforce, registered,
#     career, wioa, programs) following CSET (2025), DOL (2025), Rolf &
#     Schindler (2025)
#
# Full lexicons: /lexicons/  (28→38, 31→35, 25→38 seed keywords)
# ─────────────────────────────────────────────────────────────────────────────

GPS_LEXICONS = {
    "state_guidance": [
        # Original VoC/NIS-derived terms
        "policy", "government", "national", "strategic", "planning",
        "regulation", "directive", "authority", "ministry", "framework",
        "oversight", "compliance", "standardization", "mandate", "governance",
        "state", "public", "institutional", "administrative", "official",
        "reform", "initiative", "bureau", "decree", "sovereignty",
        "supervision", "inspection", "accreditation",
        # Expanded: Chinese higher education governance discourse (v2)
        "cultivation", "collaborative", "regional", "industrial", "mode",
        "pathways", "quality", "coordinated", "guided", "governmental",
        "coordinating", "nationwide", "planned", "tertiary", "double",
    ],
    "social_coordination": [
        # Original VoC/NIS-derived terms
        "apprenticeship", "dual", "vocational", "training", "standards",
        "occupation", "chambers", "qualification", "union", "tripartite",
        "co-determination", "partnership", "negotiation", "consensus",
        "collective", "stakeholder", "employer", "professional", "craft",
        "guild", "social", "dialogue", "cooperation", "agreement",
        "committee", "board", "council", "representation",
        # Expanded: German VoC-specific terms (v2)
        "digitalization", "occupational", "modernization", "unions",
        "centred", "remuneration", "bipartite", "works", "certified",
        "recognised", "systematic", "legitimate", "durable",
    ],
    "market_drive": [
        # Original VoC/NIS-derived terms
        "platform", "market", "innovation", "corporate", "commercial",
        "startup", "credential", "competition", "investment", "enterprise",
        "business", "profit", "revenue", "technology", "digital", "data",
        "algorithm", "machine", "software", "provider", "vendor", "product",
        "service", "customer", "demand", "capital", "edtech", "online",
        "micro", "bootcamp", "workforce",
        # Expanded: U.S. workforce policy discourse (v2)
        "registered", "career", "wioa", "programs", "sector", "private",
        "employment", "industries", "employers", "skilled", "upskilling",
        "reskilling", "certificates", "competency", "apprenticeships",
        "talent", "outcomes",
    ],
}

STOPWORDS = set("""
a about above after again against all also although an and any are aren't as at
be because been before being below between both but by can't cannot could couldn't
did didn't do does doesn't doing don't down during each few for from further get
got had hadn't has hasn't have haven't having he her here hers herself him himself
his how however i if in into is isn't it its itself let me more most mustn't my
myself no nor not of off on once only or other ought our ours ourselves out over
own same shan't she should shouldn't so some such than that that's the their
theirs them themselves then there these they this those through to too under until
up very was wasn't we were weren't what when where which while who whom why will
with won't would wouldn't you your yours yourself yourselves also study paper this
research results findings propose approach suggest using through examine analysis
based article review
""".split())


# ─────────────────────────────────────────────────────────────────────────────
def preprocess(text):
    """Lowercase, remove punctuation, filter stopwords."""
    tokens = re.sub(r"[^a-z\s]", " ", str(text).lower()).split()
    return [t for t in tokens if t not in STOPWORDS and len(t) > 2]


# ─────────────────────────────────────────────────────────────────────────────
def run_lda(tokenized, k_range=(4, 9), passes=20, random_state=42):
    """Stage 1: LDA topic modeling with coherence-based k selection."""
    from gensim import corpora
    from gensim.models import LdaModel
    from gensim.models.coherencemodel import CoherenceModel
    import math

    dictionary = corpora.Dictionary(tokenized)
    dictionary.filter_extremes(no_below=2, no_above=0.95, keep_n=800)
    corpus_bow = [dictionary.doc2bow(t) for t in tokenized]

    best = {"k": None, "cv": -1, "model": None}
    cv_scores = {}
    for k in range(*k_range):
        model = LdaModel(
            corpus=corpus_bow, id2word=dictionary, num_topics=k,
            random_state=random_state, passes=passes, alpha="auto", eta="auto",
        )
        cm = CoherenceModel(model=model, texts=tokenized,
                            dictionary=dictionary, coherence="c_v")
        cv = cm.get_coherence()
        cv_scores[k] = round(cv, 4)
        if cv > best["cv"]:
            best = {"k": k, "cv": cv, "model": model}

    perp = math.exp(-best["model"].log_perplexity(corpus_bow))
    doc_topics = [
        [dict(best["model"].get_document_topics(bow, minimum_probability=0))
         .get(i, 0) for i in range(best["k"])]
        for bow in corpus_bow
    ]
    topics_kw = {
        i: [w for w, _ in best["model"].show_topic(i, topn=10)]
        for i in range(best["k"])
    }
    return {
        "best_k": best["k"],
        "cv_score": round(best["cv"], 4),
        "perplexity": round(perp, 1),
        "cv_scores": cv_scores,
        "topics_keywords": topics_kw,
        "doc_topic_proportions": doc_topics,
        "dictionary": dictionary,
        "corpus_bow": corpus_bow,
    }


# ─────────────────────────────────────────────────────────────────────────────
def compute_gps(raw_texts, countries, lexicons=None):
    """Stage 2: Governance Pattern Score via TF-IDF-weighted keyword ratios."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    if lexicons is None:
        lexicons = GPS_LEXICONS

    vocab = list(dict.fromkeys(
        lexicons["state_guidance"] +
        lexicons["social_coordination"] +
        lexicons["market_drive"]
    ))
    vec = TfidfVectorizer(vocabulary=vocab, use_idf=True, smooth_idf=True)
    tfidf_m = vec.fit_transform(raw_texts).toarray()
    fn = list(vec.get_feature_names_out())

    sg = [i for i, f in enumerate(fn) if f in lexicons["state_guidance"]]
    sc = [i for i, f in enumerate(fn) if f in lexicons["social_coordination"]]
    md = [i for i, f in enumerate(fn) if f in lexicons["market_drive"]]
    ai = sg + sc + md

    def gps(v, dim):
        n = v[dim].sum(); d = v[ai].sum()
        return n / d if d > 0 else 0.0

    results = {}
    for cty in sorted(set(countries)):
        idx = [i for i, c in enumerate(countries) if c == cty]
        g1 = np.mean([gps(tfidf_m[i], sg) for i in idx])
        g2 = np.mean([gps(tfidf_m[i], sc) for i in idx])
        g3 = np.mean([gps(tfidf_m[i], md) for i in idx])
        tot = g1 + g2 + g3
        if tot > 0:
            g1n, g2n, g3n = g1 / tot, g2 / tot, g3 / tot
        else:
            g1n = g2n = g3n = 1 / 3
        dom = ["state_guidance", "social_coordination", "market_drive"][
            np.argmax([g1n, g2n, g3n])
        ]
        results[cty] = {
            "GPS1_state": round(g1n, 3),
            "GPS2_social": round(g2n, 3),
            "GPS3_market": round(g3n, 3),
            "n": len(idx),
            "dominant": dom,
        }
    return results


# ─────────────────────────────────────────────────────────────────────────────
def run_classification(texts, countries, target_countries=None):
    """Stage 3: TF-IDF + Random Forest LOOCV classification."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import LeaveOneOut, cross_val_predict
    from sklearn.metrics import accuracy_score, f1_score, classification_report
    from sklearn.preprocessing import LabelEncoder

    if target_countries is None:
        target_countries = ["China", "Germany", "USA"]

    mask = [c in target_countries for c in countries]
    t3 = [texts[i] for i, m in enumerate(mask) if m]
    c3 = [countries[i] for i, m in enumerate(mask) if m]

    tfidf = TfidfVectorizer(max_features=400, ngram_range=(1, 2),
                             sublinear_tf=True)
    X = tfidf.fit_transform(t3).toarray()
    le = LabelEncoder()
    y = le.fit_transform(c3)

    clf = RandomForestClassifier(
        n_estimators=300, max_depth=12,
        class_weight="balanced", random_state=42
    )
    y_pred = cross_val_predict(clf, X, y, cv=LeaveOneOut())
    acc = accuracy_score(y, y_pred)
    f1m = f1_score(y, y_pred, average="macro")
    report = classification_report(y, y_pred, target_names=le.classes_,
                                   digits=3)

    # Baseline
    X_base = TfidfVectorizer(max_features=100, ngram_range=(1, 1)
                              ).fit_transform(t3).toarray()
    y_base = cross_val_predict(clf, X_base, y, cv=LeaveOneOut())

    return {
        "n_docs": len(t3),
        "country_distribution": dict(Counter(c3)),
        "loocv_accuracy": round(acc, 4),
        "macro_f1": round(f1m, 4),
        "baseline_accuracy": round(accuracy_score(y, y_base), 4),
        "baseline_f1": round(f1_score(y, y_base, average="macro"), 4),
        "report": report,
    }


# ─────────────────────────────────────────────────────────────────────────────
def build_network(tokenized, min_cooc=2, max_edges=500):
    """Stage 4: Keyword co-occurrence network."""
    cooc = defaultdict(int)
    for toks in tokenized:
        uniq = list(set(toks))
        for w1, w2 in itertools.combinations(sorted(uniq), 2):
            if len(w1) > 3 and len(w2) > 3:
                cooc[(w1, w2)] += 1

    edges = [(w1, w2, c) for (w1, w2), c in cooc.items() if c >= min_cooc]
    edges.sort(key=lambda x: -x[2])
    nodes = set(w for e in edges for w in [e[0], e[1]])

    # Betweenness centrality on top edges
    bc_top5 = []
    try:
        import networkx as nx
        G = nx.Graph()
        for w1, w2, cnt in edges[:max_edges]:
            G.add_edge(w1, w2, weight=cnt)
        bc = nx.betweenness_centrality(G, normalized=True)
        bc_top5 = sorted(bc.items(), key=lambda x: -x[1])[:5]
    except ImportError:
        pass

    return {
        "n_nodes": len(nodes),
        "n_edges": len(edges),
        "top_edges": edges[:20],
        "top_bc_nodes": bc_top5,
    }


# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="CGA Pipeline — Computational Governance Analytics"
    )
    parser.add_argument("--corpus", default="corpus.csv",
                        help="CSV with columns: title, abstract, country")
    parser.add_argument("--output", default="results/",
                        help="Output directory")
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────────
    df = pd.read_csv(args.corpus)
    required = {"title", "abstract", "country"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must have columns: {required}")

    df["abstract"] = df["abstract"].fillna("")
    df["text"] = (df["title"] + ". " + df["abstract"]).str.strip()
    df = df[df["text"].str.split().str.len() > 20].copy()
    texts = df["text"].tolist()
    countries = df["country"].tolist()
    print(f"Loaded {len(texts)} documents  |  {dict(Counter(countries))}")

    tokenized = [preprocess(t) for t in texts]
    raw_texts = [" ".join(t) for t in tokenized]

    # ── Stage 1: LDA ──────────────────────────────────────────────────────────
    print("\n[Stage 1] LDA topic modeling ...")
    lda_res = run_lda(tokenized, random_state=args.random_state)
    print(f"  Best k={lda_res['best_k']}, C_v={lda_res['cv_score']}, "
          f"Perplexity={lda_res['perplexity']}")
    for k, kws in lda_res["topics_keywords"].items():
        print(f"  T{k}: {kws}")

    # ── Stage 2: GPS ──────────────────────────────────────────────────────────
    print("\n[Stage 2] GPS computation ...")
    gps_res = compute_gps(raw_texts, countries)
    gps_df = pd.DataFrame(gps_res).T
    gps_df.to_csv(os.path.join(args.output, "gps_scores.csv"))
    print(gps_df.to_string())

    # ── Stage 3: Classification ────────────────────────────────────────────────
    print("\n[Stage 3] RF LOOCV classification ...")
    clf_res = run_classification(texts, countries)
    print(f"  LOOCV Acc={clf_res['loocv_accuracy']:.3f}  "
          f"Macro-F1={clf_res['macro_f1']:.3f}")
    print(clf_res["report"])
    with open(os.path.join(args.output, "classification_report.txt"), "w") as f:
        f.write(clf_res["report"])

    # ── Stage 4: Network ──────────────────────────────────────────────────────
    print("\n[Stage 4] Co-occurrence network ...")
    net_res = build_network(tokenized)
    print(f"  Nodes={net_res['n_nodes']}, Edges(≥2)={net_res['n_edges']}")
    edge_df = pd.DataFrame(net_res["top_edges"], columns=["word1", "word2", "count"])
    edge_df.to_csv(os.path.join(args.output, "network_edges.csv"), index=False)

    # ── Save results ──────────────────────────────────────────────────────────
    results = {
        "corpus": {"n": len(texts), "by_country": dict(Counter(countries))},
        "lda": {k: v for k, v in lda_res.items()
                if k not in ("model", "dictionary", "corpus_bow",
                             "doc_topic_proportions")},
        "gps": {k: {kk: float(vv) for kk, vv in v.items()
                    if kk != "dominant"}
                for k, v in gps_res.items()},
        "classification": {k: v for k, v in clf_res.items() if k != "report"},
        "network": {k: v for k, v in net_res.items()
                    if k not in ("top_edges",)},
    }
    with open(os.path.join(args.output, "lda_results.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nAll results saved to: {args.output}")
    print("Pipeline complete ✓")


if __name__ == "__main__":
    main()

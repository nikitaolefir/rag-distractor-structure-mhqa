import re
from collections import Counter

import numpy as np

from dsmhqa.embed import embed
from dsmhqa.entities import entities
from dsmhqa.retrieval import BM25, Dense, rrf


def _tok(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def _norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(s).lower())).strip()


class RetrievedPool:
    def __init__(self, questions, model_name, df_frac=0.02, log=print):
        corpus = {}
        for q in questions:
            for p in q["passages"]:
                corpus.setdefault(p["title"], p["text"])
        self.titles = list(corpus)
        self.texts = [corpus[t] for t in self.titles]
        self.index = {t: i for i, t in enumerate(self.titles)}
        log(f"pool corpus: {len(self.titles)} passages")
        self.emb = np.asarray(embed(self.texts, model_name))
        self.bm = BM25([_tok(x) for x in self.texts])
        self.dense = Dense(self.emb)
        self.ent = entities(self.texts, self.titles)
        df = Counter(e for s in self.ent for e in s)
        self.drop_ent = {e for e, k in df.items() if k > df_frac * len(self.titles)}
        log(f"pool entities: {len(df)} distinct; dropping {len(self.drop_ent)} corpus-common "
            f"(document frequency > {df_frac:.0%})")
        self.model_name = model_name

    def retrieve(self, question, k, depth=100):
        qemb = np.asarray(embed([question], self.model_name)[0])
        fused = rrf([self.bm.rank(_tok(question), depth), self.dense.rank(qemb, depth)])
        return fused, qemb

    def candidates(self, q, gold_passages, size, gold_dup=0.88, depth=100):
        gt = {p["title"] for p in gold_passages}
        gx = {p["text"] for p in gold_passages}
        ans = _norm(q["answer"])
        qemb = np.asarray(embed([q["question"]], self.model_name)[0])
        fused = rrf([self.bm.rank(_tok(q["question"]), depth), self.dense.rank(qemb, depth)])
        gidx = [self.index[t] for t in gt if t in self.index]
        gemb = np.asarray(embed([p["text"] for p in gold_passages], self.model_name))
        out, dropped = [], Counter()
        for i in fused:
            if len(out) >= size:
                break
            if self.titles[i] in gt or self.texts[i] in gx:
                dropped["gold"] += 1
                continue
            if len(ans) >= 3 and ans in _norm(self.texts[i]):
                dropped["leak"] += 1
                continue
            if float((self.emb[i] @ gemb.T).max()) > gold_dup:
                dropped["near_dup"] += 1
                continue
            out.append(i)
        return out, dropped, qemb, gemb, gidx

import re

import spacy

_NLP = None
KEEP = {"PERSON", "ORG", "GPE", "LOC", "FAC", "WORK_OF_ART", "EVENT"}
BROAD = {
    "united states", "united states of america", "america", "united kingdom",
    "great britain", "england", "scotland", "wales", "ireland", "france", "germany",
    "italy", "spain", "portugal", "europe", "asia", "africa", "canada", "australia",
    "india", "china", "russia", "japan", "mexico", "brazil", "soviet union",
    "new york", "new york city", "los angeles", "london", "paris", "berlin", "rome",
    "moscow", "tokyo", "chicago", "washington", "california", "texas",
}


def _nlp():
    global _NLP
    if _NLP is None:
        _NLP = spacy.load("en_core_web_sm", disable=["lemmatizer", "textcat"])
    return _NLP


def _norm(s):
    s = re.sub(r"^(the|a|an)\s+", "", s.lower().strip())
    return re.sub(r"[^a-z0-9 ]", " ", s).strip()


def entities(texts, titles):
    out = []
    for doc, title in zip(_nlp().pipe(texts, batch_size=64), titles):
        ttok = set(re.findall(r"[a-z]+", title.lower()))
        es = set()
        for e in doc.ents:
            if e.label_ not in KEEP:
                continue
            n = _norm(e.text)
            if len(n) < 4 or n in BROAD or any(c.isdigit() for c in n):
                continue
            if len(n.split()) == 1 and n in ttok:
                continue
            es.add(n)
        out.append(es)
    return out

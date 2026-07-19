import itertools

from datasets import load_dataset


def load_hotpotqa(split="validation", limit=None):
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=split, streaming=True)
    if limit:
        ds = itertools.islice(ds, limit)
    out = []
    for ex in ds:
        titles = ex["context"]["title"]
        paras = [" ".join(s) for s in ex["context"]["sentences"]]
        gold = set(ex["supporting_facts"]["title"])
        passages = [
            {"title": t, "text": p, "gold": t in gold}
            for t, p in zip(titles, paras)
        ]
        out.append({
            "qid": ex["id"],
            "question": ex["question"],
            "answer": ex["answer"],
            "type": ex.get("type"),
            "hops": 2,
            "passages": passages,
        })
    return out


def load_2wiki(split="validation", limit=None):
    ds = load_dataset("framolfese/2WikiMultihopQA", split=split, streaming=True)
    if limit:
        ds = itertools.islice(ds, limit)
    out = []
    for ex in ds:
        titles = ex["context"]["title"]
        paras = [" ".join(s) for s in ex["context"]["sentences"]]
        gold = set(ex["supporting_facts"]["title"])
        passages = [
            {"title": t, "text": p, "gold": t in gold}
            for t, p in zip(titles, paras)
        ]
        out.append({
            "qid": ex["id"],
            "question": ex["question"],
            "answer": ex["answer"],
            "type": ex.get("type"),
            "hops": 2,
            "passages": passages,
        })
    return out


def load_musique(split="validation", limit=None):
    ds = load_dataset("dgslibisey/MuSiQue", split=split, streaming=True)
    if limit:
        ds = itertools.islice(ds, limit)
    out = []
    for ex in ds:
        passages = [
            {"title": p["title"], "text": p["paragraph_text"], "gold": p["is_supporting"]}
            for p in ex["paragraphs"]
        ]
        out.append({
            "qid": ex["id"],
            "question": ex["question"],
            "answer": ex["answer"],
            "type": None,
            "hops": len(ex["question_decomposition"]),
            "passages": passages,
        })
    return out


def load_questions(dataset, split="validation", limit=None):
    if dataset == "hotpotqa":
        return load_hotpotqa(split, limit)
    if dataset == "2wiki":
        return load_2wiki(split, limit)
    if dataset == "musique":
        return load_musique(split, limit)
    raise ValueError(dataset)


def gold(q):
    return [p for p in q["passages"] if p["gold"]]


def distractors(q):
    return [p for p in q["passages"] if not p["gold"]]

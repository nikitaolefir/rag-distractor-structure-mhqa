import argparse

from dsmhqa.config import load_config
from dsmhqa.construction import build_pair
from dsmhqa.data import distractors, load_questions
from dsmhqa.embed import embed
from dsmhqa.readers import LocalReader
from dsmhqa.scoring import exact_match


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()
    cfg = load_config(args.config)
    c = cfg.get("construction")

    questions = load_questions(cfg.get("data.dataset"), limit=args.n)
    model_name = cfg.get("embedding.model")

    hits = 0
    for q in questions:
        d = distractors(q)
        if len(d) < 2 * c["n_distractors"]:
            continue
        de = embed([p["text"] for p in d], model_name)
        qe = embed([q["question"]], model_name)[0]
        if build_pair(q["qid"], de, qe, n=c["n_distractors"],
                      clustered_min=c["clustered_min"], diffuse_max=c["diffuse_max"],
                      gap_min=c["gap_min"], floor=c["floor"], mode=c["mode"], tol=c["tol"]):
            hits += 1
    yield_rate = hits / len(questions)

    spec = cfg.get("readers")[0]
    reader = LocalReader(spec["name"], spec["model_id"])
    errors = 0
    for q in questions:
        pred = reader.answer(q["question"], [(p["title"], p["text"]) for p in q["passages"]])
        errors += 1 - exact_match(pred, q["answer"])
    error_rate = errors / len(questions)

    print(f"pair_yield={yield_rate:.3f} baseline_error={error_rate:.3f}")
    print("GO" if yield_rate >= 0.03 and error_rate >= 0.20 else "REVIEW")


if __name__ == "__main__":
    main()

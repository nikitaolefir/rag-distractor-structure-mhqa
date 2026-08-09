import argparse
import json
import sys

import pandas as pd

from dsmhqa.audit import (answer_leak, check_balance, check_provenance, check_structure,
                          composition, entity_balance)
from dsmhqa.config import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--conditions", required=True)
    ap.add_argument("--balance", required=True)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--entity-sample", type=int, default=300)
    ap.add_argument("--out", default="results/audit_report.json")
    args = ap.parse_args()
    cfg = load_config(args.config)
    c = cfg.get("construction")

    conditions = json.load(open(args.conditions))
    balance = pd.read_csv(args.balance)

    print(f"AUDIT  {args.conditions}  (n={len(conditions)})\n")
    print("composition")
    for line in composition(conditions):
        print(line)

    checks = []
    print("\nprovenance")
    checks += check_provenance(conditions, args.split)
    print("\nstructure")
    checks += check_structure(conditions, c["n_distractors"])
    print("\ncontamination of the manipulation")
    leak_rows, leak_checks = answer_leak(conditions)
    checks += leak_checks
    print("\nbalance")
    checks += check_balance(balance, c["tol"], c["gtol"], c.get("gap_min", 0.20))
    print("\nentity balance (the R2 confound)")
    ent, ent_checks = entity_balance(conditions, sample=args.entity_sample)
    checks += ent_checks

    seen = set()
    for status, msg in checks:
        if msg in seen:
            continue
        seen.add(msg)
        print(f"  [{status:4s}] {msg}")

    fails = [m for s, m in checks if s == "FAIL"]
    warns = [m for s, m in checks if s == "WARN"]
    json.dump({"n": len(conditions), "fails": fails, "warns": warns, "entity": ent,
               "leak_asymmetric": sum(1 for a, b in leak_rows if a != b)},
              open(args.out, "w"), indent=2)
    print(f"\n{len(fails)} FAIL, {len(warns)} WARN -> {args.out}")
    if fails:
        print("\nAUDIT FAILED")
        sys.exit(1)
    print("\nAUDIT PASSED" + (" (with warnings to report in the thesis)" if warns else ""))


if __name__ == "__main__":
    main()

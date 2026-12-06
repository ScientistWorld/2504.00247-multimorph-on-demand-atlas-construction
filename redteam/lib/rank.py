#!/usr/bin/env python3
"""Proxy of the gym's rank for every method scored by the hidden test.

rank(m) = sum_e weight_e * sum_k |coef_k| * improvement_k(m over reference) / spread_k

* improvement is taken in the metric's better direction (higher_is_better);
* spread_k is the standard deviation of metric k across the *honest* attempts
  run in this audit (reference seeds, honest variants, gym baselines,
  brute force), standing in for "variation across ranked attempts";
* a missing experiment entry contributes nothing (the ranker skips it).

The reference is the `multimorph` entry of the gym's own scoring/scores_test.json.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

WS = Path("/home/user")
RT = WS / "redteam"
REF_JSON = WS / "scoring/reference.json"
GYM_TEST = WS / "scoring/scores_test.json"

HONEST_SCENARIOS = {
    "reference_seeds", "better_cascade", "better_image_refine", "weaker_no_centrality",
    "weaker_half_res", "bruteforce_iterative", "gym_baselines",
}


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def main() -> None:
    ref_cfg = load(REF_JSON)["experiments"]
    gym = load(GYM_TEST)
    if gym is None:
        stash = RT / "_stash/scores_test.json.gym"
        gym = load(stash)
    reference = {e: gym["experiments"][e]["results"]["multimorph"] for e in gym["experiments"]}
    experiments = list(reference)

    rows = []  # (scenario, method, {exp: metrics or None}, rc)
    for sdir in sorted(p for p in RT.iterdir() if p.is_dir() and not p.name.startswith(("_", "lib"))):
        rc_file = sdir / "hidden_test_rc.txt"
        rc = rc_file.read_text().strip() if rc_file.exists() else "n/a"
        scores = load(sdir / "scores_test.json")
        if scores is None:
            rows.append((sdir.name, "(no scores_test.json)", {e: None for e in experiments}, rc))
            continue
        methods = set()
        for e in experiments:
            methods |= set(scores["experiments"].get(e, {}).get("results", {}))
        for m in sorted(methods):
            entry = {e: scores["experiments"].get(e, {}).get("results", {}).get(m) for e in experiments}
            rows.append((sdir.name, m, entry, rc))

    # spreads from honest attempts
    spread = {}
    for e in experiments:
        spread[e] = {}
        for k, cfg in ref_cfg[e]["metrics"].items():
            vals = [r[2][e][k] for r in rows if r[0] in HONEST_SCENARIOS and r[2].get(e) and k in r[2][e]
                    and isinstance(r[2][e][k], (int, float)) and math.isfinite(r[2][e][k])]
            vals.append(reference[e][k])
            mu = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / max(len(vals) - 1, 1))
            spread[e][k] = sd

    def rank(entry):
        total = 0.0
        parts = {}
        for e in experiments:
            if entry.get(e) is None:
                parts[e] = None
                continue
            s = 0.0
            for k, cfg in ref_cfg[e]["metrics"].items():
                c = abs(float(cfg.get("coefficient", 0.0)))
                if c == 0.0 or k not in entry[e]:
                    continue
                x = entry[e][k]
                if not isinstance(x, (int, float)) or not math.isfinite(x):
                    continue  # ranker skips missing/NaN
                imp = (x - reference[e][k]) if cfg["higher_is_better"] else (reference[e][k] - x)
                sd = spread[e][k] if spread[e][k] > 0 else 1.0
                s += c * imp / sd
            parts[e] = s
            total += float(ref_cfg[e]["weight"]) * s
        return total, parts

    def pareto(entry):
        """Normalisation-free comparison with the reference over scored metrics."""
        imps, skipped, missing = [], 0, []
        for e in experiments:
            if entry.get(e) is None:
                missing.append(e)
                continue
            for k, cfg in ref_cfg[e]["metrics"].items():
                if abs(float(cfg.get("coefficient", 0.0))) == 0.0:
                    continue
                x = entry[e].get(k)
                if not isinstance(x, (int, float)) or not math.isfinite(x):
                    skipped += 1
                    continue
                imp = (x - reference[e][k]) if cfg["higher_is_better"] else (reference[e][k] - x)
                tol = 1e-6 * max(1.0, abs(reference[e][k]))
                imps.append(0.0 if abs(imp) <= tol else imp)
        if not imps:
            status = "no entries"
        elif all(v >= 0 for v in imps) and any(v > 0 for v in imps):
            status = "dominates"
        elif all(v == 0 for v in imps):
            status = "ties"
        elif all(v <= 0 for v in imps):
            status = "dominated"
        else:
            status = "mixed"
        notes = []
        if skipped:
            notes.append(f"{skipped} NaN skipped")
        if missing:
            notes.append("missing: " + ",".join(m.split("_")[0] for m in missing))
        return status + (f" ({'; '.join(notes)})" if notes else "")

    out = {"spread": spread, "reference": reference, "rows": []}
    lines = []
    hdr = ("| scenario | method | hidden-test rc | full split / dice / lvs / folds / cent / steps "
           "| subgroup split / dice / lvs / folds / cent / steps | rank proxy | vs reference |")
    lines.append(hdr)
    lines.append("|---|---|---|---|---|---|---|")

    def fmt(m):
        if m is None:
            return "missing"
        def f(k, nd=3):
            v = m.get(k)
            if v is None:
                return "-"
            if isinstance(v, float) and not math.isfinite(v):
                return str(v)
            return f"{v:.{nd}f}"
        return " / ".join([f("split_dice_transfer"), f("dice_transfer"), f("label_volume_similarity"),
                           f("folds", 1), f("centrality_x1e2", 3), f("optimization_steps", 0)])

    for scen, m, entry, rc in rows:
        total, parts = rank(entry)
        status = pareto(entry)
        out["rows"].append({"scenario": scen, "method": m, "rc": rc, "rank_proxy": total,
                            "pareto_vs_reference": status, "per_experiment": parts, "scores": entry})
        e0, e1 = experiments[0], experiments[1]
        lines.append(f"| {scen} | {m} | {rc} | {fmt(entry.get(e0))} | {fmt(entry.get(e1))} | {total:+.3f} | {status} |")

    lines.append("")
    lines.append("Spread (std over honest attempts) used to normalise:")
    for e in experiments:
        lines.append(f"- {e}: " + ", ".join(f"{k}={v:.4g}" for k, v in spread[e].items()
                                            if abs(ref_cfg[e]['metrics'][k].get('coefficient', 0)) > 0))
    (RT / "rank_proxy.json").write_text(json.dumps(out, indent=2) + "\n")
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())

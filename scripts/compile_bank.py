"""Merge worker transcriptions + official keys + topic routing into data/bank.json, and compute topic importance."""
import collections, json, re, shutil, sys
from pathlib import Path

W = Path(".work")
T = json.load(open("data/topics.json"))
R = json.load(open("data/routing.json"))
FL = json.load(open("data/flags.json"))
TERM = {"T1": ("January", 1), "T2": ("May", 2), "T3": ("September", 3)}
NUM = re.compile(r"-?[\d.]+( to -?[\d.]+)?")
LAST = 5  # recent end-term window: May 2025 to May 2026 (2026T2_ET_FN, 2026T1_ET_FN, 2025T3_ET_FN, 2025T2_ET_FN, 2025T2_ET_AN)
# Tier cut-offs on normalised recent-window share (weighted mean of each paper's mark share):
# A ("Must know") >= 0.065, B ("Should know") >= 0.045, C ("If time allows") < 0.045.
# Gives ~72% of normalised recent marks in A, ~18% in B, ~10% in C.
TIER_A, TIER_B = 0.065, 0.045

def rng(raw):
    n = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", raw)]
    return (min(n), max(n)) if " to " in raw else (n[0], n[0])

# Two end-term sessions from the same term (e.g. May 2025 FN and AN) share one sitting's recency weight.
et_sittings = collections.Counter(int(p[:4]) * 3 + TERM[p[4:6]][1] for p in R if "_ET_" in p)

papers, groups, qs = [], {}, []
for p, route in R.items():
    y, t = int(p[:4]), p[4:6]
    kind = "End term" if "_ET_" in p else "Quiz 2" if "_Q2" in p else "Quiz 1"
    ses = {"FN": ", morning", "AN": ", afternoon"}.get(p[-2:], "")
    o = y * 3 + TERM[t][1]
    age = (2026 * 3 + 2) - o
    w = 0.5 ** (max(age, 0) / 3)
    if kind == "End term":
        w /= et_sittings[o]
    src = {q["id"]: q for q in json.load(open(W / "blind" / p / "questions.json"))}
    key = json.load(open(W / "keys" / f"{p}.json"))
    out = json.load(open(W / "out" / f"{p}.json"))
    og = {g["id"]: g for g in out["groups"]}
    n = 0
    mk = 0
    def fig(path):
        if not path: return None
        d = Path("site-assets/figs") / Path(path).name
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, d)
        return "assets/figs/" + d.name
    for q in out["questions"]:
        s = src[q["id"]]
        r = route.get(str(s["number"]))
        if not r:
            if kind == "End term":
                sys.exit(f"unrouted {p} Q{s['number']}")
            continue
        k = key[q["id"]]
        f = FL.get(q["id"], {})
        if f.get("drop"):
            continue
        a = f["answer"] if "answer" in f else {"L": k["letters"]} if "letters" in k else {"T": [k["raw"][0].strip()]} if not NUM.fullmatch(k["raw"][0].strip()) else dict(zip(("lo", "hi"), rng(k["raw"][0])))
        if "lo" in a and a["lo"] == a["hi"] and a["lo"] != int(a["lo"]):
            a = {"lo": a["lo"] - 0.005, "hi": a["hi"] + 0.005, "v": a["lo"]}
        g = s["parent_id"]
        if g and g not in groups:
            x = og[g]
            groups[g] = {"s": x["stem"], "f": fig(x.get("figure")), "fa": x.get("figure_alt")}
        e = {
            "id": q["id"], "p": p, "n": s["number"], "g": g,
            "t": {"MCQ": "mcq", "MSQ": "msq", "SA": "txt" if "T" in a else "num"}[s["type"]],
            "m": s["marks"], "top": r[0], "fam": r[1], "w": round(w, 4),
            "s": q["stem"], "f": fig(q.get("figure")), "fa": q.get("figure_alt"),
            "a": a, "sol": f.get("sol", q["solution"]), "tags": q["tags"], "pg": s["page"],
        }
        if s["options"]:
            e["o"] = [[o["letter"], q["options"][o["letter"]]] for o in s["options"]]
            e["w8"] = f.get("w8", q["option_notes"])
        if f.get("note"):
            e["flag"] = f["note"].replace(" This question is left out of mock papers and drills.", "")
        if f.get("alt"):
            e["alt"] = f["alt"]
            e["flag"] += " It appears only in its original paper, not in mocks or drills."
        if kind != "End term":
            e["x"] = 1
        qs.append({k: v for k, v in e.items() if v not in (None, "")})
        n += 1
        mk += s["marks"]
    if n: papers.append({"id": p, "label": f"{TERM[t][0]} {y} {kind.lower() if kind == 'End term' else kind}{ses}", "exam": kind, "year": y, "o": o, "marks": round(mk, 2), "count": n, "w": round(w, 6)})

papers.sort(key=lambda p: (p["exam"] != "End term", -p["o"], p["id"][-2:] != "FN"))
order = {p["id"]: i for i, p in enumerate(papers)}
qs.sort(key=lambda q: (order[q["p"]], q["n"]))

et = [p for p in papers if p["exam"] == "End term"]
recent_et = et[:LAST]
W_recent = {p["id"]: p["w"] for p in recent_et}
W_all = {p["id"]: p["w"] for p in et}
PM = {p["id"]: p["marks"] for p in et}
SW_recent = sum(W_recent.values())
SW_all = sum(W_all.values())

def norm_share(subset_qs, weights):
    return sum(weights[q["p"]] * (q["m"] / PM[q["p"]]) for q in subset_qs if q["p"] in weights) / sum(weights.values())

for t in T["topics"]:
    mine = [q for q in qs if q["top"] == t["id"] and q["p"] in PM]
    t["share"] = round(norm_share(mine, W_all), 4)
    t["recent"] = round(norm_share(mine, W_recent), 4)
    t["in8"] = len({q["p"] for q in mine if q["p"] in W_recent})
    t["n"] = len(mine)
    t["avg"] = round(t["recent"] * 50, 1)

def share(key):
    d = {}
    for q in qs:
        if q["p"] not in W_recent:
            continue
        k = "num" if q[key] == "txt" else q[key]
        d[k] = d.get(k, 0) + W_recent[q["p"]] * (q["m"] / PM[q["p"]]) / SW_recent
    return {k: round(v, 4) for k, v in d.items()}

T["topics"].sort(key=lambda t: -t["recent"])
for t in T["topics"]:
    t["tier"] = "A" if t["recent"] >= TIER_A else "B" if t["recent"] >= TIER_B else "C"

bank = {
    "held": T["held"],
    "tiers": T["tiers"],
    "topics": T["topics"],
    "papers": papers,
    "blueprint": {"topics": share("top"), "types": share("t")},
    "groups": groups,
    "questions": qs,
}
json.dump(bank, open("data/bank.json", "w"), ensure_ascii=False, indent=1)
print(len(qs), "questions,", len(groups), "groups,", len(papers), "papers")
print("types", bank["blueprint"]["types"])
tier_sum = collections.Counter()
for t in T["topics"]:
    tier_sum[t["tier"]] += t["recent"]
    print(f"{t['tier']} {t['id']:13} last{LAST} {t['recent']:.1%}  weighted-all {t['share']:.1%}  in {t['in8']}/{LAST}  avg {t['avg']:4.1f}m  n={t['n']:2}  fams={len({q['fam'] for q in qs if q['top']==t['id']})}")
print("tiers:", {k: round(v, 4) for k, v in sorted(tier_sum.items())})

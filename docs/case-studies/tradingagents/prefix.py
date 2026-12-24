"""How much of each prompt starts exactly like an earlier prompt of the same run (at least 1,024 tokens, which is what a cache needs)."""
import glob, json, os, sys
def reuse(sent):
    total = same = 0
    for i, p in enumerate(sent):
        total += len(p); best = max((len(os.path.commonprefix([p, q])) for q in sent[:i]), default=0)
        same += best if best >= 4096 else 0
    return total, same
for n in sys.argv[1:] or ("default", "deep"):
    rows = []
    for f in sorted(glob.glob(f"home-{n}/sent-*.json")):
        d = json.load(open(f)); reports = d["shared"][1:]
        moved = []
        for p in d["sent"]:
            if all(r in p for r in reports):
                for r in reports: p = p.replace(r, "(above)")
                p = "\n".join(reports) + "\n" + p
            moved.append(p)
        rows.append((*reuse(d["sent"]), *reuse(moved)))
    t, a, t2, b = (sum(r[i] for r in rows) / len(rows) / 4 for i in range(4))
    print(f"{n}: {t:,.0f} tokens a run; starts like an earlier prompt: {a:,.0f} ({a/t:.0%}); with the reports first: {b:,.0f} ({b/t2:.0%})")

"""
copy_diag.py - Step 0 diagnostic 1 of PLATEAU_PLAN.md: where does the request get lost on its way to the code?
Copyright (c) 2026 Talmeez Ahmad (Apache-2.0)

For each benchmark answer (<think> plan + code) and the spec of its prompt, three hops:
  prompt -> plan : does the plan's Requirements line name the asked colour hex / count?
  plan   -> code : does the code contain the plan's hex? (and how far, in tokens, is the first use from the plan)
  prompt -> code : does the code contain the asked hex?
  python tools/copy_diag.py <bench_dir> <ids.json> LABEL=log [LABEL=log ...]
"""
import json
import re
import sys


def rd(p):
    b = open(p, "rb").read()
    return b.decode("utf-16", errors="replace") if b[:2] in (b"\xff\xfe", b"\xfe\xff") else b.decode("utf-8", "replace")


def main():
    bench, ids = sys.argv[1], json.load(open(sys.argv[2]))
    specs = {json.loads(l)["id"]: json.loads(l) for l in open(bench + "/specs.jsonl", encoding="utf-8")}
    rows = []
    print(f"{'checkpoint':14s} {'n':>3s} {'prompt->plan hex':>17s} {'plan->code hex':>15s} {'prompt->code hex':>17s} {'prompt->plan count':>19s}  token gap plan->code (median / max)")
    for arg in sys.argv[3:]:
        label, log = arg.split("=", 1)
        S = {int(i): s for i, s in re.findall(r"<<<COSMIC_SAMPLE (\d+)>>>\r?\n(.*?)\r?\n<<<COSMIC_END>>>", rd(log), re.S)}
        pp = pc = pk = ppc = n = nc = 0
        gaps = []
        for i, sid in enumerate(ids):
            sp = specs[sid]
            ms = sp["checks"].get("meshes", []) if isinstance(sp.get("checks"), dict) else []
            if not ms or i not in S:
                continue
            ans = S[i].split("Assistant:", 1)[-1]
            think, _, code = ans.partition("</think>")
            if not code:
                continue
            col = ms[0].get("color")
            cnt = ms[0].get("min")
            plan_hex = re.findall(r"0x[0-9a-f]{6}", think)
            code_hex = re.findall(r"0x[0-9a-f]{6}", code)
            n += 1
            if cnt is not None:
                m = re.search(r"Requirements: (\d+) x", think)
                ppc += bool(m and int(m.group(1)) == cnt)
            if col is None:
                continue
            want = "0x%06x" % col
            nc += 1
            pp += want in plan_hex
            pk += want in code_hex
            if plan_hex:
                ok = plan_hex[0] in code_hex
                pc += ok
                if ok:
                    gaps.append((think.count("") + code.index(plan_hex[0])) / 1.87)
        gaps.sort()
        med = gaps[len(gaps) // 2] if gaps else float("nan")
        print(f"{label:14s} {n:3d} {pp:>8d}/{nc:<8d} {pc:>7d}/{nc:<7d} {pk:>8d}/{nc:<8d} {ppc:>9d}/{n:<9d}  {med:6.0f} / {max(gaps) if gaps else float('nan'):.0f}")


if __name__ == "__main__":
    main()

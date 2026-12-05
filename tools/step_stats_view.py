"""Summarise a --step-stats CSV (one line per optimizer step) around loss spikes.

Usage: python tools/step_stats_view.py stats.csv [--window 6] [--jump 0.25]

A spike is a step whose loss (bits/token) is more than --jump above the median of the previous 10 steps.
For every spike it prints the steps around it with the lm-head / router logit peaks, expert load and, per
tensor group, the largest block update (update RMS / lr) and the largest raw gradient block RMS.
"""
import csv
import statistics
import sys


def main():
    args = sys.argv[1:]
    path = args[0]
    window = int(args[args.index("--window") + 1]) if "--window" in args else 6
    jump = float(args[args.index("--jump") + 1]) if "--jump" in args else 0.25
    rows = list(csv.DictReader(open(path, newline="")))
    rows = [r for r in rows if int(r["step"]) > 0]
    groups = [k[:-4] for k in rows[0] if k.endswith("_upd")]
    groups = [g for g in groups if any(float(r[g + "_upd"]) > 0 for r in rows)]
    loss = [float(r["loss_bits"]) for r in rows]
    spikes = []
    for i in range(10, len(rows)):
        if loss[i] - statistics.median(loss[i - 10:i]) > jump:
            if not spikes or i - spikes[-1] > window:
                spikes.append(i)
    print(f"{len(rows)} steps, {len(spikes)} spikes (jump > {jump} bits over the 10-step median)")

    def show(lo, hi):
        print("step  loss    lm_lgt  rt_lgt(L)   cnt min/max | " + " ".join(f"{g[:9]:>14}" for g in groups))
        for r in rows[lo:hi]:
            cells = " ".join(f"{float(r[g + '_upd']):7.2f}/{float(r[g + '_grms']):6.0e}" for g in groups)
            print(f"{int(r['step']):4d} {float(r['loss_bits']):6.3f} {float(r['lm_logit_absmax']):7.1f} "
                  f"{float(r['router_logit_absmax']):6.1f}({int(r['router_layer']):2d}) "
                  f"{int(r['cnt_min']):5d}/{int(r['cnt_max']):5d} | {cells}")

    if not spikes:
        show(max(0, len(rows) - window), len(rows))
    for i in spikes:
        print(f"\n--- spike at step {rows[i]['step']} (cells = max update RMS / lr / max gradient RMS) ---")
        show(max(0, i - window), min(len(rows), i + window))


if __name__ == "__main__":
    main()

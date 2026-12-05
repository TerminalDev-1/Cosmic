"""Summarise a --step-stats CSV (one line per optimizer step) around loss spikes.

Usage: python tools/step_stats_view.py stats.csv [--window 6] [--jump 0.25] [--k 4] [--hold 5]
       python tools/step_stats_view.py --selftest stats.csv [more.csv ...]

A spike is a step where the loss (bits/token) jumps well above its recent level AND stays up:
  * baseline = median of the previous 20 steps, noise = their standard deviation (not a MAD-style estimate: mixed
    batches have heavy tails, regular 2-bit batches next to a 1.2-bit median, which a MAD ignores);
  * the mean loss of that step and the next --hold - 1 steps is more than max(--jump, --k x noise / sqrt(--hold))
    above the baseline (averaging --hold steps divides the batch noise by sqrt(--hold)), and
  * the step itself is more than max(--jump, 2 x noise) above it (the onset). The spike is reported at that onset step
    (within a couple of steps of the true start: single steps are noisy, and the printout shows +-6 steps).
Per-step training loss is a single batch, so on mixed data (HTML pages, stories and Python in one run) it swings by
half a bit or more from batch to batch. The old rule (any single step 0.25 bits over the 10-step median) flagged that
noise: 73 "spikes" on the Stage 1 rerun that had none. Real divergence keeps the loss up for many steps.
--selftest checks the detector on real CSVs: 0 detections on the clean runs, and synthetic spikes (a +1.5 / +3 bit jump
that decays over 25 steps, the shape of the original Stage 1 spikes) injected into them must all be found.
For every spike it prints the steps around it with the lm-head / router logit peaks, expert load and, per
tensor group, the largest block update (update RMS / lr) and the largest raw gradient block RMS.
"""
import csv
import math
import statistics
import sys

BASE = 20


def find_spikes(loss, jump=0.25, k=4.0, hold=5, gap=None):
    """Indices of loss spikes (see module doc). After a spike, the next one must start after the loss recovers."""
    spikes, i, n = [], BASE, len(loss)
    while i < n:
        prev = loss[i - BASE:i]
        med = statistics.median(prev)
        noise = statistics.pstdev(prev)
        thr = max(jump, k * noise / math.sqrt(hold))  # noise of a hold-step mean is noise / sqrt(hold)
        ahead = loss[i:min(n, i + hold)]
        if (len(ahead) >= min(3, hold) and loss[i] - med > max(jump, 2.0 * noise)
                and statistics.fmean(ahead) - med > thr):
            spikes.append(i)  # the onset step
            j = i + 1  # skip until the loss is back within the threshold (the same spike, not a new one)
            while j < n and statistics.fmean(loss[j:j + hold]) - med > thr / 2:
                j += 1
            i = max(j, i + (gap or hold))
            continue
        i += 1
    return spikes


def load(path):
    rows = list(csv.DictReader(open(path, newline="")))
    return [r for r in rows if int(r["step"]) > 0]


def selftest(paths):
    ok = True
    for p in paths:
        loss = [float(r["loss_bits"]) for r in load(p)]
        found = find_spikes(loss)
        print(f"  clean {p.split('/')[-1].split(chr(92))[-1]}: {len(loss)} steps, {len(found)} detected (want 0)")
        ok &= not found
        for height in (1.5, 3.0):
            starts = list(range(BASE + 20, len(loss) - 30, 120))
            inj = list(loss)
            for s in starts:
                for t in range(25):
                    inj[s + t] += height * math.exp(-t / 8)
            got = find_spikes(inj)
            hit = sum(any(s - 2 <= g <= s + 2 for g in got) for s in starts)
            extra = sum(not any(s - 2 <= g <= s + 2 for s in starts) for g in got)
            print(f"    +{height} bit spikes: injected {len(starts)}, found {hit}, false {extra}")
            ok &= hit == len(starts) and extra == 0
    print("[PASS]" if ok else "[FAIL]", "spike detector self-test")
    return ok


def main():
    args = sys.argv[1:]
    if args and args[0] == "--selftest":
        sys.exit(0 if selftest(args[1:]) else 1)
    path = args[0]
    window = int(args[args.index("--window") + 1]) if "--window" in args else 6
    jump = float(args[args.index("--jump") + 1]) if "--jump" in args else 0.25
    k = float(args[args.index("--k") + 1]) if "--k" in args else 4.0
    hold = int(args[args.index("--hold") + 1]) if "--hold" in args else 5
    rows = load(path)
    groups = [k_[:-4] for k_ in rows[0] if k_.endswith("_upd")]
    groups = [g for g in groups if any(float(r[g + "_upd"]) > 0 for r in rows)]
    loss = [float(r["loss_bits"]) for r in rows]
    spikes = find_spikes(loss, jump, k, hold, window)
    print(f"{len(rows)} steps, {len(spikes)} spikes ({hold}-step mean loss > max({jump}, {k:g} x noise / sqrt({hold})) "
          f"over the {BASE}-step median)")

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

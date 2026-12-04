"""
profile_breakdown.py - Where does one Cosmic training step spend its time?
Copyright (c) 2026 Talmeez Ahmad (Apache-2.0)

Reads an Nsight Systems trace exported to SQLite (nsys export --type sqlite <run>.nsys-rep) and reports, over the
training window only (from the first optimizer kernel to the last one, so init, self-tests and the initial eval are
left out):

  - GPU time per category of work (matmuls, MoE routing, optimizer, PCIe copies, recurrence kernels, ...)
  - GPU idle time inside the window (no kernel, copy or memset running): time the GPU waits on the CPU
  - copies per direction (host->device, device->host, device->device), bytes and time
  - per micro-step averages (one micro-step = one emb_bwd_emb_kernel launch)

  python tools/profile_breakdown.py <trace.sqlite> [out.json]
"""

import json
import sqlite3
import sys
from collections import defaultdict

CATS = [  # first match wins, matched against the lower-cased kernel name
    ("optimizer (Cosmic Optimizer v4)", ("cosmic_optimizer",)),
    ("INT8 expert dequant", ("dequant_block64",)),
    ("MoE routing / gather / scatter", ("moe_",)),
    ("memory recurrence (Scoped Attention + grid + WIPE)", ("cosmic_memory",)),
    ("knowledge.rs", ("knowledge_",)),
    ("Cosmic Attention slots", ("cosmic_slots",)),
    ("loss (fused CE)", ("fused_ce",)),
    ("RMSNorm", ("rmsnorm",)),
    ("embedding", ("emb_",)),
    ("SwiGLU", ("swiglu",)),
    ("matmuls (cuBLAS GEMM)", ("gemm", "cutlass", "sm80_", "sm86_", "sm89_", "ampere_", "ada_", "xmma", "splitk",
                                "gemv", "cublas")),
    ("casts / adds / other elementwise", ("",)),
]
COPY_KIND = {1: "host->device", 2: "device->host", 8: "device->device", 10: "peer"}


def cat_of(name):
    n = name.lower()
    for c, keys in CATS:
        if any(k in n for k in keys):
            return c
    return CATS[-1][0]


def union_len(iv):
    iv.sort()
    tot, cs, ce = 0, None, None
    for s, e in iv:
        if cs is None or s > ce:
            if cs is not None:
                tot += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    if cs is not None:
        tot += ce - cs
    return tot


def main(db, out=None):
    con = sqlite3.connect(db)
    q = con.execute
    names = dict(q("SELECT id, value FROM StringIds"))
    kern = [(s, e, names[n]) for s, e, n in q("SELECT start, end, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL")]
    opt = [(s, e) for s, e, n in kern if "cosmic_optimizer" in n]
    w0, w1 = min(s for s, _ in opt), max(e for _, e in opt)
    span = w1 - w0
    inwin = lambda s, e: s >= w0 and e <= w1
    kern = [k for k in kern if inwin(k[0], k[1])]
    micro = sum(1 for _, _, n in kern if n.startswith("emb_bwd_emb"))
    copies = [(s, e, k, b) for s, e, k, b in q("SELECT start, end, copyKind, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY")
              if inwin(s, e)]
    try:
        msets = [(s, e) for s, e in q("SELECT start, end FROM CUPTI_ACTIVITY_KIND_MEMSET") if inwin(s, e)]
    except sqlite3.OperationalError:
        msets = []

    by_cat = defaultdict(lambda: [0, 0])
    by_kernel = defaultdict(lambda: [0, 0])
    for s, e, n in kern:
        by_cat[cat_of(n)][0] += e - s
        by_cat[cat_of(n)][1] += 1
        by_kernel[n][0] += e - s
        by_kernel[n][1] += 1
    by_copy = defaultdict(lambda: [0, 0, 0])
    for s, e, k, b in copies:
        d = COPY_KIND.get(k, f"kind {k}")
        by_copy[d][0] += e - s
        by_copy[d][1] += 1
        by_copy[d][2] += b
    busy = union_len([(s, e) for s, e, _ in kern] + [(s, e) for s, e, _, _ in copies] + msets)
    idle = span - busy

    # host-blocking API calls (synchronous cudaMemcpy, cudaMemset, syncs) in the window
    sync_calls = defaultdict(lambda: [0, 0])
    try:
        for s, e, n in q("SELECT start, end, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME"):
            if s >= w0 and e <= w1:
                nm = names.get(n, "?")
                if nm.startswith(("cudaMemcpy_", "cudaMemcpy(", "cudaMemset_", "cudaDeviceSynchronize",
                                  "cudaStreamSynchronize")) or nm in ("cudaMemcpy", "cudaMemset"):
                    sync_calls[nm][0] += 1
                    sync_calls[nm][1] += e - s
    except sqlite3.OperationalError:
        pass

    ms = lambda ns: ns / 1e6
    rows = []
    for c, (t, cnt) in sorted(by_cat.items(), key=lambda x: -x[1][0]):
        rows.append((c, t, cnt))
    for d, (t, cnt, b) in sorted(by_copy.items(), key=lambda x: -x[1][0]):
        rows.append((f"copy {d}", t, cnt))
    res = dict(trace=db, window_ms=round(ms(span), 1), micro_steps=micro,
               ms_per_micro_step=round(ms(span) / max(micro, 1), 1),
               gpu_busy_pct=round(100 * busy / span, 1), gpu_idle_pct=round(100 * idle / span, 1),
               breakdown=[dict(what=c, ms_per_micro=round(ms(t) / max(micro, 1), 2),
                               pct_of_window=round(100 * t / span, 1), calls_per_micro=round(cnt / max(micro, 1), 1))
                          for c, t, cnt in rows],
               copies=[dict(direction=d, mb_per_micro=round(b / max(micro, 1) / 2**20, 1),
                            gb_per_s=round(b / max(t, 1), 2), calls_per_micro=round(cnt / max(micro, 1), 1))
                       for d, (t, cnt, b) in by_copy.items()],
               host_blocking_calls=[dict(api=k, per_micro=round(v[0] / max(micro, 1), 1),
                                         ms_per_micro=round(ms(v[1]) / max(micro, 1), 2))
                                    for k, v in sorted(sync_calls.items(), key=lambda x: -x[1][1])],
               top_kernels=[dict(name=n[:90], ms_per_micro=round(ms(t) / max(micro, 1), 2),
                                 calls_per_micro=round(c / max(micro, 1), 1))
                            for n, (t, c) in sorted(by_kernel.items(), key=lambda x: -x[1][0])[:15]])
    print(json.dumps(res, indent=1))
    if out:
        json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)

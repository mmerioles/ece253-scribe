"""BEDSR-Net on the classical branch's synthetic test set, scored the same way (experiments.py synth).

The pages are experiments.synth_pair: each scan rendered clean, then under a seeded cast shadow with
penumbra sigma_p = 2, 8, 32 or 96 px. ft_train.py never saw them (it has its own generator and font text).
The classical numbers are read from shadow/results/synth.csv.

    uv run --group shadow shadow/learned/synth_bedsr.py --run ft1
Writes shadow/learned/results/<run>/synth.csv and synth_summary.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SHADOW = HERE.parent
sys.path[:0] = [str(SHADOW / "classic"), str(HERE)]
import eval_shadow as ev  # noqa: E402
import experiments as ex  # noqa: E402
import run_bedsr as rb  # noqa: E402

CLASSICAL = ("raw", "bako21", "m1", "m12", "closediv")
KEYS = ("psnr", "psnr_lines", "ssim", "ssim_lines", "F_otsu_r1", "H", "rho_Y")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default="ft1")
    ap.add_argument("--size", default="2048x1536")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--sheets", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--weights", type=Path, default=HERE / "weights", help="fine-tuned weights (manifest-checked)")
    ap.add_argument("--results", type=Path, help="results folder (default: learned/results/<run>)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    size = rb.parse_size(args.size)
    bedsr = SHADOW / "third_party" / "bedsr"
    rb.verify_files(bedsr)
    rb.verify_finetuned(args.weights)
    rb.fp32_strict()
    dev = torch.device(args.device)
    models = {"pre": rb.build_models(bedsr, dev), args.run: rb.build_models(bedsr, dev, args.weights)}
    variants = [("pre", "direct"), (args.run, "direct"), (args.run, "ratio")]
    rows = []
    t0 = time.time()
    for sheet in args.sheets:
        for sp in ex.SIGMA_P:
            C, O, m, shade = ex.synth_pair(sheet, sp)
            mk = ex.synth_masks(sheet, m, shade)
            for tag, mode in variants:
                benet, gen = models[tag]
                r = rb.run_one(benet, gen, O.astype(np.uint8), size, dev, False, mode)
                scores = ex.synth_scores(r["photo"].astype(np.float32), C, mk)
                rows.append(dict(sheet=sheet, sigma_p=sp, cond=rb.variant_name(size, tag, mode),
                                 **{k: scores[k] for k in KEYS}))
            print(f"sheet {sheet:2d} sigma_p {sp:3d}: "
                  + "  ".join(f"{r['cond']} {r['psnr']:.2f}" for r in rows[-len(variants):])
                  + f"   ({time.time() - t0:.0f} s)", flush=True)
    res = args.results or HERE / "results" / args.run
    res.mkdir(parents=True, exist_ok=True)
    ex.write_csv(res / "synth.csv", rows)
    if args.sheets != list(range(1, 11)):
        return

    classical = [r for r in ex.read_csv(ex.RESULTS / "synth.csv") if r["cond"] in CLASSICAL]
    allrows = classical + ex.read_csv(res / "synth.csv")
    conds = list(CLASSICAL) + [rb.variant_name(size, t, mo) for t, mo in variants]

    def per_sheet(c, sp, k):
        return np.array([np.mean([float(r[k]) for r in allrows if r["cond"] == c and int(r["sigma_p"]) == sp
                                  and int(r["sheet"]) == s]) for s in range(1, 11)])

    summary = {c: {sp: {k: float(per_sheet(c, sp, k).mean()) for k in ("psnr", "ssim", "F_otsu_r1", "H", "rho_Y")}
                   for sp in ex.SIGMA_P} for c in conds}
    tests = {}
    for t, mo in variants[1:]:
        b = rb.variant_name(size, t, mo)
        for ref in ("m12", "bako21", conds[len(CLASSICAL)]):
            for sp in ex.SIGMA_P:
                tests[f"PSNR sigma_p={sp}: {b} - {ref}"] = ev.paired_stats(per_sheet(b, sp, "psnr") - per_sheet(ref, sp, "psnr"))
    (res / "synth_summary.json").write_text(json.dumps(dict(mean=summary, paired=tests), indent=2))
    print("\nmean PSNR (dB) on the classical synthetic set, n = 10 sheets per sigma_p:")
    print(f"{'cond':30s}" + "".join(f"{'sp=' + str(sp):>9s}" for sp in ex.SIGMA_P))
    for c in conds:
        print(f"{c:30s}" + "".join(f"{summary[c][sp]['psnr']:9.2f}" for sp in ex.SIGMA_P))
    print("\npaired per-sheet differences:")
    for k, v in tests.items():
        print(f"  {k:58s} {v['mean']:+6.2f} dB  95% CI [{v['lo']:+.2f}, {v['hi']:+.2f}]  p {v['p']:.3f}")


if __name__ == "__main__":
    main()

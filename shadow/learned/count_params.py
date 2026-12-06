"""Count BEDSR-Net parameters and estimate memory without running the model on any image.

Each checkpoint's pickle is scanned statically first (pickletools: nothing is executed), then loaded with
torch.load(weights_only=True). The model definitions are imported by file path (sys.path untouched) and
loaded with strict=True. Activation memory is estimated from layer shapes; no forward pass is run.

    uv run --group shadow python -I shadow/learned/count_params.py
"""
from __future__ import annotations

import argparse
import importlib.util
import pickletools
import sys
import zipfile
from collections import OrderedDict
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
BEDSR = HERE.parent / "third_party" / "bedsr"
MODELS_PKG = BEDSR / "repo" / "libs" / "models"
WEIGHTS = BEDSR / "weights"
CKPTS = {
    "BE-Net": "pretrained_benet.prm",
    "SR-Net generator": "pretrained_g_srnet.prm",
    "SR-Net discriminator": "pretrained_d_srnet.prm",
}
# what a plain state_dict checkpoint should reference
EXPECTED_GLOBALS = {"collections.OrderedDict", "torch._utils._rebuild_tensor_v2", "torch._utils._rebuild_parameter",
                    "torch.FloatStorage", "torch.LongStorage"}
MB = 1024**2
GB = 1024**3


def pickle_globals(path):
    """Globals referenced by the data.pkl inside a torch zip checkpoint, found by decoding opcodes only.
    STACK_GLOBAL takes module and name from the two previous string pushes (maybe via the memo)."""
    with zipfile.ZipFile(path) as zf:
        pkl = [n for n in zf.namelist() if n.endswith("data.pkl")]
        if len(pkl) != 1:
            raise RuntimeError(f"{path.name}: expected one data.pkl, got {pkl}")
        data = zf.read(pkl[0])
    str_ops = {"SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8"}
    found, memo, recent = set(), {}, []
    top_is_str = False
    for op, arg, _ in pickletools.genops(data):
        name = op.name
        if name == "GLOBAL":
            found.add(arg.replace(" ", ".").replace("\n", "."))
        elif name in str_ops:
            recent.append(arg)
        elif name in {"BINPUT", "LONG_BINPUT", "PUT", "MEMOIZE"}:
            memo[len(memo) if name == "MEMOIZE" else int(arg)] = recent[-1] if top_is_str else None
            continue                             # memo ops leave the stack top alone
        elif name in {"BINGET", "LONG_BINGET", "GET"}:
            recent.append(memo.get(int(arg)))
            top_is_str = isinstance(recent[-1], str)
            continue
        elif name == "STACK_GLOBAL":
            found.add(f"{recent[-2]}.{recent[-1]}")
        top_is_str = name in str_ops
    return found


def load_state_dict(path):
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(sd, dict):
        raise TypeError(f"{path.name}: expected a state_dict, got {type(sd)}")
    return OrderedDict((k[7:] if k.startswith("module.") else k, v) for k, v in sd.items())


def count_state_dict(sd):
    is_buf = lambda k: k.endswith(("running_mean", "running_var", "num_batches_tracked"))  # noqa: E731
    return (sum(v.numel() for k, v in sd.items() if not is_buf(k)),
            sum(v.numel() for k, v in sd.items() if is_buf(k)))


def import_bedsr_models():
    spec = importlib.util.spec_from_file_location("bedsr_models", MODELS_PKG / "__init__.py",
                                                  submodule_search_locations=[str(MODELS_PKG)])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["bedsr_models"] = pkg
    spec.loader.exec_module(pkg)
    return pkg.models


def module_counts(net):
    return (sum(p.numel() for p in net.parameters() if p.requires_grad),
            sum(p.numel() for p in net.parameters()),
            sum(b.numel() for b in net.buffers()))


class Live:
    """Tracks live tensor sizes and the peak of their sum."""

    def __init__(self):
        self.live = {}
        self.peak = 0

    def alloc(self, name, n):
        self.live[name] = n
        self.peak = max(self.peak, sum(self.live.values()))

    def free(self, *names):
        for n in names:
            self.live.pop(n, None)


def benet_floats(h, w):
    """BE-Net: 4 stride-1 3x3 convs (3->32->32->128->128) at full resolution, global max-pool, Linear."""
    px = h * w
    chans = [3, 32, 32, 128, 128]
    lv = Live()
    lv.alloc("in", chans[0] * px)
    prev = "in"
    for i, c in enumerate(chans[1:]):
        lv.alloc(f"a{i}", c * px)
        if prev != "in":
            lv.free(prev)
        prev = f"a{i}"
    # the repo's Grad-CAM keeps every conv input/output for autograd, and backward adds ~2 maps of 128 ch
    return {"no_grad": lv.peak, "grad_cam": sum(chans) * px + 2 * 128 * px}


def generator_floats(h, w):
    """Peak live floats of one no-grad SR-Net forward: the ST-CGAN U-Net, 8 stride-2 convs down (Cv4 used 3x),
    6 transposed convs up (CvT7 used 3x), skip concats. ReLUs are in place; BatchNorm and tanh allocate."""
    def sz(c, d):
        return c * (h // d) * (w // d)

    lv = Live()
    lv.alloc("in", sz(7, 1))
    enc = [("x0", 64, 2, False), ("x1", 128, 4, True), ("x2", 256, 8, True), ("x3", 512, 16, True),
           ("x4_1", 512, 32, True), ("x4_2", 512, 64, True), ("x4_3", 512, 128, True), ("x5", 512, 256, False)]
    for name, c, d, bn in enc:
        lv.alloc(name + "_conv", sz(c, d))
        if bn:
            lv.alloc(name, sz(c, d))
            lv.free(name + "_conv")
        else:
            lv.live[name] = lv.live.pop(name + "_conv")
    lv.alloc("x6_conv", sz(512, 128))
    lv.alloc("x6", sz(512, 128))
    lv.free("x6_conv", "x5")
    prev = "x6"
    dec = [("x4_3", "x7_1", 512, 64), ("x4_2", "x7_2", 512, 32), ("x4_1", "x7_3", 512, 16),
           ("x3", "x8", 256, 8), ("x2", "x9", 128, 4), ("x1", "x10", 64, 2)]
    for skip, out, c, d in dec:
        cat = f"cat_{out}"
        lv.alloc(cat, lv.live[prev] + lv.live[skip])
        lv.free(prev, skip)
        lv.alloc(out + "_conv", sz(c, d))
        lv.alloc(out, sz(c, d))
        lv.free(out + "_conv", cat)
        prev = out
    lv.alloc("cat5", lv.live[prev] + lv.live["x0"])
    lv.free(prev, "x0")
    lv.alloc("out_conv", sz(3, 1))
    lv.alloc("out", sz(3, 1))
    return lv.peak


def memory_table(weights_bytes):
    sizes = [("256 x 256 (training crop size)", 256, 256),
             ("1024 x 768 (repo demo resize)", 1024, 768),
             ("4096 x 3072 (our photos, <=3910x2815, padded /256)", 4096, 3072)]
    lines = [f"{'input (H x W)':<52}{'BE-Net no_grad':>16}{'BE-Net Grad-CAM':>17}{'SR-Net G':>11}{'total*':>10}"]
    for label, h, w in sizes:
        be = benet_floats(h, w)
        g = generator_floats(h, w)
        # while G runs, the colour (3 ch) and attention (1 ch) maps also exist at full resolution
        total = max(be["grad_cam"], g + 4 * h * w) * 4 + weights_bytes
        lines.append(f"{label:<52}{be['no_grad'] * 4 / GB:>12.2f} GiB{be['grad_cam'] * 4 / GB:>13.2f} GiB"
                     f"{g * 4 / GB:>7.2f} GiB{total / GB:>6.2f} GiB")
    lines.append("* rough peak = max(BE-Net with Grad-CAM, SR-Net G) activations + weights;"
                 " float32, batch 1, excludes framework overhead and image I/O.")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", type=Path, default=WEIGHTS)
    args = ap.parse_args()
    print(f"torch {torch.__version__}  |  weights dir: {args.weights}\n")

    print("== checkpoints (static pickle scan, then torch.load(weights_only=True))")
    state_dicts, ckpt_params = {}, {}
    for net_name, fname in CKPTS.items():
        path = args.weights / fname
        globs = pickle_globals(path)
        sd = state_dicts[net_name] = load_state_dict(path)
        p, b = count_state_dict(sd)
        ckpt_params[net_name] = p
        print(f"{net_name:<22} {fname:<24} {path.stat().st_size / MB:8.2f} MiB  "
              f"{len(sd):3d} tensors  params {p:>12,}  buffers {b:>7,}")
        print(f"{'':<22} pickle globals: {sorted(globs)}")
        if globs - EXPECTED_GLOBALS:
            print(f"{'':<22} !! unexpected globals: {sorted(globs - EXPECTED_GLOBALS)}")

    print("\n== instantiated networks (CPU, strict=True load)")
    m = import_bedsr_models()
    # built directly: the repo's factory functions call torch.load without weights_only
    nets = {"BE-Net": m.BENet(in_channels=3, out_channels=3),
            "SR-Net generator": m.Generator(in_channels=7, out_channels=3),
            "SR-Net discriminator": m.Discriminator(in_channels=6)}
    inference, weights_bytes = 0, 0
    for net_name, net in nets.items():
        res = net.load_state_dict(state_dicts[net_name], strict=True)
        trainable, _, buffers = module_counts(net)
        match = "OK" if trainable == ckpt_params[net_name] else "MISMATCH"
        print(f"{net_name:<22} trainable {trainable:>12,}  buffers {buffers:>7,}  "
              f"checkpoint cross-check: {match}  (missing={len(res.missing_keys)}, "
              f"unexpected={len(res.unexpected_keys)})")
        if net_name != "SR-Net discriminator":
            inference += trainable
            weights_bytes += sum(t.numel() * t.element_size() for t in net.state_dict().values())

    g = nets["SR-Net generator"]
    shared = {"Cv4 (encoder, applied 3x)": sum(p.numel() for p in g.Cv4.parameters()),
              "CvT7 (decoder, applied 3x)": sum(p.numel() for p in g.CvT7.parameters())}
    unshared = sum(p.numel() for p in g.parameters()) + 2 * sum(shared.values())
    d = module_counts(nets["SR-Net discriminator"])[0]
    print("\n== totals")
    print(f"inference (BE-Net + SR-Net generator), trainable params: {inference:,}  ({inference / 1e6:.2f} M)")
    print(f"training only (discriminator):                           {d:,}  ({d / 1e6:.2f} M)")
    print(f"all three networks:                                      {inference + d:,}")
    print(f"inference weights in memory (fp32, incl. BN buffers):    {weights_bytes / MB:.1f} MiB")
    print("\nweight sharing in this port's generator:")
    for k, v in shared.items():
        print(f"  {k}: {v:,} params")
    print(f"  generator params if those blocks were NOT shared: {unshared:,}  ({unshared / 1e6:.2f} M)")

    print("\n== rough float32 activation memory, batch 1 (analytic, no forward pass)")
    for line in memory_table(weights_bytes):
        print(line)
    print("SR-Net needs H and W divisible by 256 (8 stride-2 downsamplings + skip concats).")


if __name__ == "__main__":
    main()

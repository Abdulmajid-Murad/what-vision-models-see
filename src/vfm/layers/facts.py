"""Print the numbers that the post on intermediate layers quotes.

    python -m vfm.layers.facts [clip|probes|combine|eomt|text|tables|post|check]

Everything in the text of the post that is a number comes from one of these
tables, so a rerun of the pipeline can be compared with the text.
"""

from __future__ import annotations

import json
import sys

import numpy as np

from vfm.charts import NAMES, ORDER
from vfm.common import FEATURES, LAB, PROBES, spair_keys
from vfm.layers.render import CLIP

LAYERS = FEATURES / CLIP / "layers"


def load(folder, key: str, suffix: str):
    path = folder / f"{key}{suffix}"
    return spair_keys(json.loads(path.read_text())) if path.exists() else None


def first(values, test) -> str:
    hits = [i + 1 for i, v in enumerate(values) if test(v)]
    return str(hits[0]) if hits else "-"


def clip() -> None:
    print("Per-block statistics on the clip. Blocks are numbered from 1.\n")
    print(f"{'model':16s} {'L':>2s} | {'smooth: b1':>10s} {'min@':>8s} {'max@':>8s} {'last':>5s} {'out':>5s} | "
          f"{'pos: b1':>7s} {'>=.9@':>5s} {'max@':>8s} {'last':>5s} {'out':>5s} | {'same-place last/out':>19s}")
    for key in ORDER:
        s = load(LAYERS, key, ".stats.json")
        if not s:
            continue
        n, p, sp = np.array(s["neighbour_cosine"]), np.array(s["position_noise"]), s["noise_same_place_cosine"]
        o = s["output"]
        print(f"{NAMES[key]:16s} {s['depth']:2d} | {n[0]:10.2f} {n.min():5.2f}@{n.argmin() + 1:<2d} {n.max():5.2f}@{n.argmax() + 1:<2d} {n[-1]:5.2f} {o['neighbour_cosine']:5.2f} | "
              f"{p[0]:7.2f} {first(p, lambda v: v >= 0.9):>5s} {p.max():5.2f}@{p.argmax() + 1:<2d} {p[-1]:5.2f} {o['position_noise']:5.2f} | "
              f"{sp[-1]:9.2f} {o['noise_same_place_cosine']:9.2f}")
    print(f"\n{'model':16s} {'L':>2s} | {'norm b1':>8s} {'last':>8s} | {'max/med: >5 from':>16s} {'peak@':>9s} {'last':>6s} | {'far>50% from':>12s} {'far last':>8s} {'reach last':>10s} | "
          f"{'write: last':>11s} {'last4':>6s} {'top@':>8s} | {'cos to last at 3/4':>18s}")
    for key in ORDER:
        s, k = load(LAYERS, key, ".stats.json"), load(LAYERS, key, ".poke.json")
        if not s or not k:
            continue
        m, w, c = np.array(s["norm_max_over_median"]), np.array(s["write_share"]), s["cosine_to_last"]
        far = np.array(k["far"])
        print(f"{NAMES[key]:16s} {s['depth']:2d} | {s['norm_mean'][0]:8.1f} {s['norm_mean'][-1]:8.1f} | {first(m, lambda v: v > 5):>16s} {m.max():6.1f}@{m.argmax() + 1:<2d} {m[-1]:6.1f} | "
              f"{first(far, lambda v: v > 0.5):>12s} {far[-1]:8.2f} {k['reach'][-1]:10.1f} | {w[-1]:11.2f} {w[-4:].sum():6.2f} {w.max():5.2f}@{w.argmax() + 1:<2d} | "
              f"{c[round(0.75 * s['depth']) - 1]:18.2f}")


def probes() -> None:
    print("Linear probes per block. best@ is the best block; last is the last block; out is after the final norm.\n")
    print(f"{'model':16s} {'L':>2s} | {'mIoU best@':>12s} {'last':>6s} {'out':>6s} | {'depth RMSE best@':>16s} {'last':>6s} {'out':>6s} | "
          f"{'PCK best@':>11s} {'last':>6s} {'out':>6s} | {'detail R2 b1':>12s} {'half@':>5s} {'last':>6s} | {'pos val last':>12s} {'noise':>6s}")
    for key in ORDER:
        r = load(PROBES / "results", key, ".json")
        if not r:
            continue
        m, d, p, x = np.array(r["miou"]), np.array(r["depth_rmse"]), np.array(r["spair"]["pck_centred"]), np.array(r["detail_r2"])
        o = r["combos"]["output"]
        print(f"{NAMES[key]:16s} {r['depth']:2d} | {m.max():9.3f}@{m.argmax() + 1:<2d} {m[-1]:6.3f} {o['miou']:6.3f} | {d.min():13.3f}@{d.argmin() + 1:<2d} {d[-1]:6.3f} {o['depth_rmse']:6.3f} | "
              f"{p.max():8.3f}@{p.argmax() + 1:<2d} {p[-1]:6.3f} {r['spair'].get('pck_output_centred', r['spair']['pck_output']):6.3f} | {x[0]:12.3f} {first(x, lambda v: v < 0.5):>5s} {x[-1]:6.3f} | "
              f"{r['position_val_r2'][-1]:12.2f} {r['position_noise_r2'][-1]:6.2f}")


def combine() -> None:
    print("Combinations of blocks: semantic mIoU / depth RMSE.\n")
    print(f"{'model':16s} | {'output':>13s} {'best block':>13s} {'last 4':>13s} {'4 taps':>13s} {'3 taps':>13s} {'mean 4 taps':>13s} {'mean all':>13s} | {'greedy depth':>26s} | "
          f"{'classes best in last block':>26s} {'oracle':>6s}")
    for key in ORDER:
        r = load(PROBES / "results", key, ".json")
        if not r:
            continue
        c = r["combos"]

        def pair(entry) -> str:
            return f"{entry['miou']:.3f}/{entry['depth_rmse']:.3f}"

        best = f"{max(r['miou']):.3f}/{min(r['depth_rmse']):.3f}"
        greedy = ",".join(str(g["added"]) for g in c["greedy_depth"]) + f" {c['greedy_depth'][-1]['depth_rmse']:.3f}"
        counted = c["classes_counted"]
        print(f"{NAMES[key]:16s} | {pair(c['output']):>13s} {best:>13s} {pair(c['last4']):>13s} {pair(c['taps4']):>13s} {pair(c['thirds']):>13s} "
              f"{pair(c['mean_taps4']):>13s} {pair(c['mean_last'][str(r['depth'])]):>13s} | {greedy:>26s} | "
              f"{c['classes_best_at_block'][-1]:>10d} of {counted:<3d} ({100 * c['classes_best_at_block'][-1] / counted:3.0f}%) {c['oracle_class_miou']:6.3f}")
    print("\nMean of the last K blocks: detail R2 / mIoU / depth RMSE")
    for key in ORDER:
        r = load(PROBES / "results", key, ".json")
        if not r:
            continue
        row = [f"K=1 {r['detail_r2'][-1]:.2f}/{r['miou'][-1]:.3f}/{r['depth_rmse'][-1]:.3f}"]
        for count, entry in r["combos"]["mean_last"].items():
            row.append(f"K={count} {entry['detail_r2']:.2f}/{entry['miou']:.3f}/{entry['depth_rmse']:.3f}")
        print(f"{NAMES[key]:16s} " + "  ".join(row))
    print("\nOutput geometry: spread of token norms (std/mean) and mean norm over sqrt(width), after the final norm, on ADE20K")
    for key in ORDER:
        r = load(PROBES / "results", key, ".json")
        if r:
            o = r["combos"]["output"]
            print(f"{NAMES[key]:16s} {o['norm_cv']:.3f}  {o['norm_mean_over_sqrt_width']:.2f}   inside the stream: min {min(r['norm_cv']):.3f}, max {max(r['norm_cv']):.3f}")


def tables() -> None:
    """The tables of the post, as Markdown."""
    rows = [(key, load(PROBES / "results", key, ".json")) for key in ORDER]
    rows = [(key, r) for key, r in rows if r]
    print("| Encoder | Blocks | Semantics: best block | mIoU there | at the output | Depth: best block | RMSE there | at the output | Correspondence: best block | PCK there | at the output |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key, r in rows:
        m, d, p = np.array(r["miou"]), np.array(r["depth_rmse"]), np.array(r["spair"]["pck_centred"])
        o = r["combos"]["output"]
        print(f"| {NAMES[key]} | {r['depth']} | {m.argmax() + 1} | {m.max():.3f} | {o['miou']:.3f} | {d.argmin() + 1} | {d.min():.3f} | {o['depth_rmse']:.3f} | "
              f"{p.argmax() + 1} | {p.max():.3f} | {r['spair'].get('pck_output_centred', r['spair']['pck_output']):.3f} |")
    print()
    print("| Encoder | Output | Best block | Last four | Four taps | Mean of four taps | Output | Best block | Last four | Four taps | Mean of four taps | Four chosen blocks |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for key, r in rows:
        c = r["combos"]
        greedy = ", ".join(str(g["added"]) for g in c["greedy_depth"])
        print(f"| {NAMES[key]} | {c['output']['miou']:.3f} | {max(r['miou']):.3f} | {c['last4']['miou']:.3f} | {c['taps4']['miou']:.3f} | {c['mean_taps4']['miou']:.3f} | "
              f"{c['output']['depth_rmse']:.3f} | {min(r['depth_rmse']):.3f} | {c['last4']['depth_rmse']:.3f} | {c['taps4']['depth_rmse']:.3f} | {c['mean_taps4']['depth_rmse']:.3f} | "
              f"{greedy}: {c['greedy_depth'][-1]['depth_rmse']:.3f} |")
    print()
    print("Average over the encoders (semantic mIoU, depth RMSE):")
    names = [("output", lambda r: r["combos"]["output"]), ("best block", None), ("last four", lambda r: r["combos"]["last4"]),
             ("four taps", lambda r: r["combos"]["taps4"]), ("three taps", lambda r: r["combos"]["thirds"]),
             ("mean of four taps", lambda r: r["combos"]["mean_taps4"]), ("mean of all", lambda r: r["combos"]["mean_last"][str(r["depth"])])]
    for name, get in names:
        if get is None:
            miou, rmse = np.mean([max(r["miou"]) for _, r in rows]), np.mean([min(r["depth_rmse"]) for _, r in rows])
        else:
            miou, rmse = np.mean([get(r)["miou"] for _, r in rows]), np.mean([get(r)["depth_rmse"] for _, r in rows])
        print(f"  {name:18s} {miou:.3f}  {rmse:.3f}")
    greedy = np.mean([r["combos"]["greedy_depth"][-1]["depth_rmse"] for _, r in rows])
    print(f"  {'four chosen blocks':18s}   -    {greedy:.3f}")
    wins = {name: 0 for name in ("output", "last4", "taps4", "thirds")}
    for _, r in rows:
        best = max(wins, key=lambda n: r["combos"][n]["miou"])
        wins[best] += 1
    print("  best recipe for mIoU, number of encoders:", wins)


def row(values, digits: int = 2, step: int = 1) -> str:
    return " ".join(f"{v:.{digits}f}" for v in values[::step])


def text() -> None:
    """The numbers quoted in the prose that the other tables do not print, section by section."""
    stats = {key: load(LAYERS, key, ".stats.json") for key in ORDER}
    pokes = {key: load(LAYERS, key, ".poke.json") for key in ORDER}
    probe = {key: load(PROBES / "results", key, ".json") for key in ORDER}
    probe = {key: r for key, r in probe.items() if r}

    print("== Smoothness: cosine to the next token, every block")
    for key in ORDER:
        print(f"{NAMES[key]:16s} {row(stats[key]['neighbour_cosine'])} | out {stats[key]['output']['neighbour_cosine']:.2f}")
    print("\n== Same place in two noise frames, every block (the models where it ends above 0.5)")
    for key in ORDER:
        if stats[key]["output"]["noise_same_place_cosine"] > 0.5:
            print(f"{NAMES[key]:16s} {row(stats[key]['noise_same_place_cosine'])} | out {stats[key]['output']['noise_same_place_cosine']:.2f}")

    print("\n== Position readout fitted on ADE20K: held-out images, then noise, every block; then the output")
    for key, r in probe.items():
        o = r["combos"]["output"]
        print(f"{NAMES[key]:16s} images {row(r['position_val_r2'])} | out {o['position_val_r2']:.2f}")
        print(f"{'':16s} noise  {row([max(v, -9.99) for v in r['position_noise_r2']])} | out {o['position_noise_r2']:.2f}")

    print("\n== Largest token norm over the median, every block (clip)")
    for key in ORDER:
        print(f"{NAMES[key]:16s} {row(stats[key]['norm_max_over_median'], 0)}")

    print("\n== Replaced patch, every block")
    for name, digits, scale in (("far_median", 2, 100), ("far_jump", 1, 1), ("moved", 2, 1)):
        print(f"-- {name}" + (", in percent of the spread" if scale == 100 else ""))
        for key in ORDER:
            if pokes[key] and name in pokes[key]:
                print(f"{NAMES[key]:16s} {row([scale * v for v in pokes[key][name]], digits)}")
    print("-- at the last block, in percent of the spread: far median, 99th percentile, RMS (ordinary in both passes), RMS (ordinary in the "
          "untouched frame); far tokens that change by more than the spread, that change sides of the outlier rule, share of the far change "
          "in the top 0.5%; near median; the replaced token; share of the other tokens that move by more than 5%")
    for key in ORDER:
        k = pokes[key]
        if k and "far_median" in k:
            print(f"{NAMES[key]:16s} {100 * k['far_median'][-1]:6.2f} {100 * k['far_p99'][-1]:6.1f} {100 * k['far_rms'][-1]:6.1f} {100 * k['far_change'][-1]:6.1f} | "
                  f"{k['far_jump'][-1]:6.1f} {k['far_flip'][-1]:6.1f} {k['far_top'][-1]:5.2f} | {100 * k['near_median'][-1]:6.2f} {100 * k['self_change'][-1]:6.0f} {100 * k['moved'][-1]:5.0f}%")

    from scipy.stats import spearmanr

    print("-- a typical far token at the last block (median) against the neighbor similarity of the output, sorted by the first")
    poked = [key for key in ORDER if pokes[key] and "far_median" in pokes[key]]
    far_last = {key: pokes[key]["far_median"][-1] for key in poked}
    smooth = {key: stats[key]["output"]["neighbour_cosine"] for key in poked}
    by_smooth = sorted(poked, key=lambda key: -smooth[key])
    for key in sorted(poked, key=far_last.get):
        k = pokes[key]
        print(f"{NAMES[key]:16s} median {100 * far_last[key]:5.2f}%  before the last block {100 * k['far_median'][-2]:5.2f}%  RMS {100 * k['far_rms'][-1]:5.1f}%  "
              f"jump {k['far_jump'][-1]:5.1f}  output smoothness {smooth[key]:.2f} (rank {by_smooth.index(key) + 1})")
    for name in ("far_median", "far_rms", "far_change"):
        rho = spearmanr([pokes[k][name][-1] for k in poked], [smooth[k] for k in poked]).statistic
        print(f"rank correlation of {name} with the smoothness of the output over {len(poked)} encoders: {rho:.2f}")

    print("\n== Share of the last block's stream written by each block; norm of the stream at 3/4 and at the end")
    for key in ORDER:
        s_, depth = stats[key], stats[key]["depth"]
        w = np.array(s_["write_share"])
        at = round(0.75 * depth) - 1
        print(f"{NAMES[key]:16s} first {w[0]:5.2f} last {w[-1]:5.2f} last four {w[-4:].sum():5.2f} largest {w.max():.2f}@{w.argmax() + 1:<2d} | cosine to last at 3/4: "
              f"{s_['cosine_to_last'][at]:.2f} | norm {s_['norm_mean'][at]:.0f} -> {s_['norm_mean'][-1]:.0f}")

    similar = np.load(PROBES / "similarity.ade.npz")
    keys = [k for k in ORDER if k in set(map(str, similar["models"]))]

    def between(metric: str, a: str, b: str) -> np.ndarray:
        name = f"{metric}:{a}|{b}"
        return similar[name] if name in similar else similar[f"{metric}:{b}|{a}"].T

    def at_share(matrix: np.ndarray, share: float) -> float:
        return float(matrix[max(0, round(share * matrix.shape[0]) - 1), max(0, round(share * matrix.shape[1]) - 1)])

    print("\n== CKA between the blocks of one model (ADE20K tokens): first-last, 3/4-last, second last-last")
    for key in keys:
        m = between("cka", key, key)
        print(f"{NAMES[key]:16s} {m[0, -1]:.2f} {m[round(0.75 * len(m)) - 1, -1]:.2f} {m[-2, -1]:.2f}")

    print("\n== CKA and shared neighbors between models at the same share of depth: mean over pairs")
    for metric in ("cka", "knn"):
        for share in (1 / 24, 0.125, 0.25, 0.5, 0.75, 1.0):
            values = [at_share(between(metric, a, b), share) for i, a in enumerate(keys) for b in keys[i + 1:]]
            # MiMo-V2.5 and Hy4 end on one large direction, which no other encoder shares.
            without = [at_share(between(metric, a, b), share) for i, a in enumerate(keys) for b in keys[i + 1:]
                       if not {"mimo-patches", "hy4-patches"} & {a, b}]
            print(f"{metric} at {share:.3f}: {np.mean(values):.3f} over {len(values)} pairs (without MiMo-V2.5 and Hy4 {np.mean(without):.3f} over {len(without)})")
    for a, b in (("clip", "pe-core"), ("dinov3", "lingbot"), ("dinov3", "cradio"), ("cradio", "sam3"), ("cradio", "siglip2"),
                 ("pe-core", "pe-spatial"), ("vjepa2", "vjepa21"), ("dinov2", "dinov3")):
        m = between("cka", a, b)
        print(f"{NAMES[a]:14s} {NAMES[b]:14s} 1/4 {at_share(m, 0.25):.2f} 1/2 {at_share(m, 0.5):.2f} 3/4 {at_share(m, 0.75):.2f} end {m[-1, -1]:.2f}")
    for a, b in (("siglip2", "hy4-patches"), ("mimo-patches", "hy4-patches"), ("inkling2-patches", "hy4-patches")):
        if a in keys and b in keys:
            m = between("cka", a, b)
            print(f"{NAMES[a]:14s} {NAMES[b]:14s} 1/4 {at_share(m, 0.25):.2f} 1/2 {at_share(m, 0.5):.2f} 3/4 {at_share(m, 0.75):.2f} end {m[-1, -1]:.2f} "
                  f"before the last block of each {m[-2, -2]:.2f}")
    for key in ("siglip2", "mimo-patches", "hy4-patches"):
        if key not in keys:
            continue
        print(f"{NAMES[key]:16s} mean CKA to the others at block 1, 1/4, 1/2, end:",
              [round(float(np.mean([at_share(between('cka', key, b), s)for b in keys if b != key])), 2) for s in (1 / 24, 0.25, 0.5, 1.0)])

    print("\n== What each block is good for: probes on which the last block is more than 0.015 behind the best block")
    groups: dict[int, list[str]] = {}
    orders = {"same": [], "depth <= PCK <= mIoU": [], "other": []}
    for key, r in probe.items():
        m, d, p = np.array(r["miou"]), np.array(r["depth_rmse"]), np.array(r["spair"]["pck_centred"])
        behind = {"mIoU": m.max() - m[-1], "depth": d[-1] - d.min(), "PCK": p.max() - p[-1]}
        lost = [f"{name} {gap:.3f}" for name, gap in behind.items() if gap > 0.015]
        groups.setdefault(len(lost), []).append(NAMES[key] + (f" ({', '.join(lost)})" if lost else ""))
        peaks = (int(m.argmax()) + 1, int(d.argmin()) + 1, int(p.argmax()) + 1)
        kind = "same" if len(set(peaks)) == 1 else "depth <= PCK <= mIoU" if peaks[1] <= peaks[2] <= peaks[0] else "other"
        orders[kind].append(f"{NAMES[key]} {peaks[0]}/{peaks[1]}/{peaks[2]}")
    for count in sorted(groups):
        print(f"on {count}: {'; '.join(groups[count])}")
    print("peaks (mIoU/depth/PCK):")
    for kind, names in orders.items():
        print(f"  {kind} ({len(names)}): {', '.join(names)}")
    print("at least one probe on which the last block is not the best block:",
          sum(not (np.argmax(r["miou"]) == np.argmin(r["depth_rmse"]) == np.argmax(r["spair"]["pck_centred"]) == r["depth"] - 1) for r in probe.values()),
          "of", len(probe))

    print("\n== Combinations")
    picks =[g["added"] / r["depth"] for r in probe.values() for g in r["combos"]["greedy_depth"]]
    print(f"chosen blocks: {len(picks)}; in the first third {sum(v <= 1 / 3 for v in picks)}, first half {sum(v <= 0.5 for v in picks)}, last third {sum(v > 2 / 3 for v in picks)}")
    print("block 5 chosen in a 24-block encoder:", [NAMES[k] for k, r in probe.items() if r["depth"] == 24 and any(g["added"] == 5 for g in r["combos"]["greedy_depth"])])
    print("last four better than spaced four, depth:", [NAMES[k] for k, r in probe.items() if r["combos"]["last4"]["depth_rmse"] < r["combos"]["taps4"]["depth_rmse"]])
    print("last four better than spaced four, mIoU:", [NAMES[k] for k, r in probe.items() if r["combos"]["last4"]["miou"] > r["combos"]["taps4"]["miou"]])
    print("spaced four below the output, mIoU:", [(NAMES[k], round(r["combos"]["taps4"]["miou"] - r["combos"]["output"]["miou"], 3)) for k, r in probe.items() if r["combos"]["taps4"]["miou"] < r["combos"]["output"]["miou"]])
    print("classes for which the last block is best, %:", [(NAMES[k], round(100 * r["combos"]["classes_best_at_block"][-1] / r["combos"]["classes_counted"])) for k, r in probe.items()])
    # iFAN compares four read-outs. The same count among the last four blocks only, from the per-class IoU of every block.
    four = []
    for key in probe:
        iou = np.load(PROBES / "results" / f"{key}.npz")["class_iou"]  # (blocks, classes), NaN where a class is not counted
        counted = ~np.isnan(iou[-1])
        four.append((NAMES[key], round(100 * float((np.nanargmax(iou[-4:, counted], axis=0) == 3).mean()))))
    print("classes for which the last block is the best of the last four, %:", four)
    print("depth: best block, and how far the last block is behind it, m:", [(NAMES[k], int(np.argmin(r["depth_rmse"])) + 1, round(r["depth_rmse"][-1] - min(r["depth_rmse"]), 3)) for k, r in probe.items()])

    print("\n== Pixels: detail R2 after block 1, last block with at least half (block/depth), detail and color at the output")
    for key, r in probe.items():
        half = max([i + 1 for i, v in enumerate(r["detail_r2"]) if v >= 0.5])
        o = r["combos"]["output"]
        print(f"{NAMES[key]:16s} {r['detail_r2'][0]:.2f}  {half:2d}/{r['depth']:<2d} ({half / r['depth']:.2f})  detail {o['detail_r2']:.3f}  color {o['colour_r2']:.2f} | at a third of the depth {r['detail_r2'][round(r['depth'] / 3) - 1]:.2f}")
    print("\n== Norm spread (std/mean) at the output and its maximum inside the stream; mean norm over sqrt(width)")
    for key, r in probe.items():
        o = r["combos"]["output"]
        print(f"{NAMES[key]:16s} {o['norm_cv']:.3f}  max inside {max(r['norm_cv']):.3f}  radius {o['norm_mean_over_sqrt_width']:.2f}")


def post_tables() -> None:
    """The two big tables of the post, as Markdown."""
    rows = [(key, load(PROBES / "results", key, ".json")) for key in ORDER]
    rows = [(key, r) for key, r in rows if r]
    best = ["| Encoder | mIoU, output | best (layer) | Depth, output | best (layer) | PCK, output | best (layer) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key, r in rows:
        m, d, c = np.array(r["miou"]), np.array(r["depth_rmse"]), np.array(r["spair"]["pck_centred"])
        o = r["combos"]["output"]
        best.append(f"| {NAMES[key]} | {o['miou']:.3f} | {m.max():.3f} ({m.argmax() + 1}) | {o['depth_rmse']:.2f} | {d.min():.2f} ({d.argmin() + 1}) | "
                    f"{r['spair'].get('pck_output_centred', r['spair']['pck_output']):.3f} | {c.max():.3f} ({c.argmax() + 1}) |")
    combine = ["| Encoder | mIoU, output | last 4 | spaced 4 | Depth, output | last 4 | spaced 4 | chosen 4 (layers) |",
               "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for key, r in rows:
        c = r["combos"]
        greedy = ", ".join(str(g["added"]) for g in c["greedy_depth"])
        combine.append(f"| {NAMES[key]} | {c['output']['miou']:.3f} | {c['last4']['miou']:.3f} | {c['taps4']['miou']:.3f} | {c['output']['depth_rmse']:.2f} | "
                       f"{c['last4']['depth_rmse']:.2f} | {c['taps4']['depth_rmse']:.2f} | {c['greedy_depth'][-1]['depth_rmse']:.2f} ({greedy}) |")
    tables = {"best": "\n".join(best), "combine": "\n".join(combine)}
    print(tables["best"], tables["combine"], sep="\n\n")


def eomt() -> None:
    path = LAB / "eomt" / "coco.json"
    if not path.exists():
        print("no EoMT results yet")
        return
    d = json.loads(path.read_text())
    print(f"{d['targets']} objects and regions in {d['images']} images; read-outs after blocks {d['blocks']}")
    print("classes for which a read-out is the best, of", d["classes_with_targets"])
    print("  by panoptic quality            ", d["classes_best_by_panoptic_quality"])
    for kind, counts in d["classes_best_by_mean_iou"].items():
        print(f"  by mean IoU, {kind:18s}", counts)
    print("  in iFAN's figure               ", d["ifan_reported_classes"])
    for kind in d["best_read_out_share"]:
        shares = " ".join(f"{100 * v:.1f}%" for v in d["best_read_out_share"][kind])
        means = " ".join(f"{v:.3f}" for v in d["mean_iou"][kind])
        print(f"{kind:13s} best mask of the four: {shares} | mean IoU {means} (range {max(d['mean_iou'][kind]) - min(d['mean_iou'][kind]):.4f}) "
              f"| an earlier mask better than the last by more than 0.05: {100 * sum(d['earlier_better_by_0.05'][kind]):.1f}%")
    print("panoptic quality", d["pq"], "things", d["pq_things"], "stuff", d["pq_stuff"])


def check() -> None:
    """The control of vfm.probes.check: how much whitening the features moves the scores."""
    for path in sorted((PROBES / "check").glob("*.json")):
        d = json.loads(path.read_text())
        if "standard" not in d:  # the controls of vfm.probes.check_fit and vfm.probes.raev2 share the folder
            continue
        s_m, w_m = np.array(d["standard"]["miou"]), np.array(d["whitened"]["miou"])
        s_d, w_d = np.array(d["standard"]["depth_rmse"]), np.array(d["whitened"]["depth_rmse"])
        blocks = d["blocks"]
        print(f"{NAMES.get(d['key'], d['key']):16s} blocks {blocks}")
        print(f"{'':16s} mIoU: largest change {np.abs(w_m - s_m).max():.3f} at block {blocks[int(np.abs(w_m - s_m).argmax())]}; "
              f"best block {blocks[int(s_m.argmax())]} standard, {blocks[int(w_m.argmax())]} whitened")
        print(f"{'':16s} depth RMSE: largest change {np.abs(w_d - s_d).max():.3f} m at block {blocks[int(np.abs(w_d - s_d).argmax())]}; "
              f"best block {blocks[int(s_d.argmin())]} standard, {blocks[int(w_d.argmin())]} whitened")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["clip", "probes", "combine", "eomt"]:
        {"clip": clip, "probes": probes, "combine": combine, "eomt": eomt, "tables": tables, "post": post_tables, "text": text, "check": check}[name]()
        print()

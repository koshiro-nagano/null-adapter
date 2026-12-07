"""Where does null_orthf (feature-level orthogonalisation) beat RGB only? Full-label setting, all common seeds.

  python -m polar.scripts.qual_orthf [--ds pgsnet] [--seed 0] [--top 6] [--worst 2] [--no_panels]

(1) Strata: per evaluation instance, the gain = mean over seeds of IoU(null_orthf) - IoU(rgb), against
    - RGB difficulty (mean RGB IoU over seeds),
    - region size (pixels at native resolution, from instances.csv),
    - mean degree of linear polarisation (DoLP) inside the region,
    - DoLP contrast: region mean minus the mean in a ring around it (polarisation edge of the object).
    Two-level bootstrap (seeds x instances) per bin, as in strata.boot.
(2) Panels: images with the largest consistent per-image gain (positive in all but at most one seed) and the most
    negative ones: intensity, polarisation (hue = AoLP, brightness = DoLP), GT with clicks, RGB only and null_orthf
    predictions (checkpoints of --seed), with per-image IoU averaged over seeds.
Writes polar/results/qual_orthf/<ds>/*.jpg and polar/results/qual_orthf/<ds>.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from polar.scripts.qualitative import colours, overlay, pol_rgb, predict, save, to_disp
from polar.scripts.strata import boot
from polar.src.data import EvalSet, features
from polar.src.inputs import Inputs
from polar.src.train import EVAL_SPLIT, build

ROOT = Path("polar/results")
A, B = "null_orthf", "rgb"


def seeds(ds):
    ok = lambda m, s: (ROOT / ds / f"{m}_nall_s{s}" / "instances.csv").exists()
    return [s for s in range(20) if ok(A, s) and ok(B, s)]


def table(ds, ss):
    d = {}
    for m in (A, B):
        for s in ss:
            df = pd.read_csv(ROOT / ds / f"{m}_nall_s{s}" / "instances.csv").set_index(["image", "region"])
            d[(m, s)] = df.iou
    t = pd.DataFrame(d)
    px = pd.read_csv(ROOT / ds / f"{B}_nall_s{ss[0]}" / "instances.csv").set_index(["image", "region"]).pixels
    return t, px


@torch.no_grad()
def pol_stats(ds, dev):
    """(image, region) -> (mean DoLP in region, mean DoLP in a ring around it), at the 256 GT resolution."""
    ev = EvalSet(ds, EVAL_SPLIT[ds])
    out = {}
    for i in range(len(ev)):
        raw, pts, tg, ids, cnt, _ = ev[i]
        if len(ids) == 0:
            continue
        p = features(ds, raw[None].to(dev))["p"][0]                          # 6, 1024, 1024
        dolp = torch.sqrt(p[:3] ** 2 + p[3:] ** 2).mean(0)                    # per-colour DoLP, averaged
        dolp = F.adaptive_avg_pool2d(dolp[None, None], tg.shape[-2:])[0, 0]
        m = tg.to(dev).float() > 0.5                                         # n, 256, 256
        ring = F.max_pool2d(m.float()[:, None], 15, 1, 7)[:, 0] > 0.5        # 7-pixel dilation (at 256)
        ring &= ~m
        for k in range(len(ids)):
            a = float(dolp[m[k]].mean()) if m[k].any() else np.nan
            b = float(dolp[ring[k]].mean()) if ring[k].any() else np.nan
            out[(i, int(ids[k]))] = (a, b)
        if i % 200 == 0:
            print("pol stats", i, len(ev), flush=True)
    return out


def strata(t, px, pol, ss, rng):
    keys = list(t.index)
    diff = [np.array([t[(A, s)][k] - t[(B, s)][k] for k in keys]) for s in ss]
    rgb = t[[(B, s) for s in ss]].mean(1).to_numpy()
    # RGB difficulty leave-one-seed-out (the seed being compared is not used to bin it: no regression to the mean)
    loo = [t[[(B, u) for u in ss if u != s]].mean(1).to_numpy() for s in ss]
    feats = {
        "RGB only の IoU (他 seed の平均)": (loo, [0, .25, .5, .75, .9, 1.0001]),
        "領域の画素数 (元解像度)": (px.loc[keys].to_numpy().astype(float), None),
        "領域内の平均 DoLP": (np.array([pol[k][0] for k in keys]), None),
        "DoLP コントラスト (領域内 − 周囲)": (np.array([pol[k][0] - pol[k][1] for k in keys]), None),
    }
    res = {}
    for name, (v, edges) in feats.items():
        vs = v if isinstance(v, list) else [v] * len(ss)                    # one binning variable per seed
        if edges is None:
            edges = np.quantile(v[~np.isnan(v)], [0, .25, .5, .75, 1]); edges[-1] += 1e-9
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sels = [~np.isnan(x) & (x >= lo) & (x < hi) for x in vs]
            n = int(np.mean([x.sum() for x in sels]))
            if min(x.sum() for x in sels) < 10:
                continue
            ci = boot([d[x] for d, x in zip(diff, sels)], rng)
            rows.append({"lo": float(lo), "hi": float(hi), "n": n, "ci": [float(x) for x in ci],
                         "rgb": float(100 * np.mean([rgb[x].mean() for x in sels]))})
        res[name] = rows
    return res


def pick(t, ss, top, worst):
    per = t.groupby(level="image").mean()
    d = pd.DataFrame({s: per[(A, s)] - per[(B, s)] for s in ss})
    mean, pos, neg = d.mean(1), (d > 0).sum(1), (d < 0).sum(1)
    good = mean[pos >= len(ss) - 1].sort_values(ascending=False).index[:top]
    bad = mean[neg >= len(ss) - 1].sort_values().index[:worst]
    rgbm = per[[(B, s) for s in ss]].mean(1)
    orthm = per[[(A, s) for s in ss]].mean(1)
    return ([(int(i), "null_orthf ≫ RGB", float(rgbm[i]), float(orthm[i]), d.loc[i].tolist()) for i in good] +
            [(int(i), "null_orthf ≪ RGB", float(rgbm[i]), float(orthm[i]), d.loc[i].tolist()) for i in bad])


def panels(ds, chosen, seed, dev, out):
    ev = EvalSet(ds, EVAL_SPLIT[ds])
    samples = {i: ev[i] for i, *_ in chosen}
    preds = {i: {} for i, *_ in chosen}
    inp = {}
    for m in (B, A):
        inp[m] = Inputs(ds, m, seed, dev, print)
        net, _ = build(m, ds)
        sd = torch.load(ROOT / ds / f"{m}_nall_s{seed}" / "trainable.pt", map_location="cpu")
        assert not net.load_state_dict(sd, strict=False).unexpected_keys
        net = net.to(dev).eval()
        for i in samples:
            raw, pts, *_ = samples[i]
            preds[i][m] = predict(net, inp[m](raw[None].to(dev)), pts, dev)
        del net
        torch.cuda.empty_cache()
    rows, pal = [], colours(256)
    for i, why, rgbm, orthm, per_seed in chosen:
        raw, pts, tg, ids, cnt, _ = samples[i]
        H, W_ = raw.shape[-2:]
        f = features(ds, raw[None].to(dev))
        c = f["c"][0].permute(1, 2, 0).clamp(0, 255).cpu().numpy()
        base = to_disp(c, H, W_).clip(0, 255)
        base = (base * min(4.0, 230 / max(np.percentile(base, 99), 1))).clip(0, 255)
        p = inp[A]._pstd(f)
        scale = float(torch.quantile(p.abs().flatten()[::97].float(), 0.95)) or 1.0
        pv = np.stack([to_disp(p[0, k].cpu().numpy(), H, W_) for k in range(6)])
        tiles = {"c": base, "p": pol_rgb(pv, scale)}
        gt = [to_disp(tg[k].numpy(), H, W_, nearest=True) > 0.5 for k in range(len(ids))]
        tiles["gt"] = overlay(base, gt, ids.tolist(), pal)
        from polar.scripts.qualitative import W
        sx, sy = W / 1024, round(W * H / W_) / 1024
        for (x, y) in pts.numpy():
            cx, cy = int(x * sx), int(y * sy)
            tiles["gt"][max(cy - 4, 0):cy + 5, max(cx - 4, 0):cx + 5] = 255
            tiles["gt"][max(cy - 2, 0):cy + 3, max(cx - 2, 0):cx + 3] = 0
        for m in (B, A):
            pm = [to_disp(preds[i][m][k].astype(np.float32), H, W_, nearest=True) > 0.5 for k in range(len(ids))]
            tiles[m] = overlay(base, pm, ids.tolist(), pal)
        files = {}
        for k, tl in tiles.items():
            fn = f"{i:04d}_{k}.jpg"; save(tl, out / fn); files[k] = f"{ds}/{fn}"
        rows.append({"image": i, "name": ev.names[i], "why": why, "n_inst": int(len(ids)), "rgb": rgbm, "orthf": orthm,
                     "per_seed": per_seed, "files": files})
        print(i, why, round(100 * rgbm, 1), round(100 * orthm, 1), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="pgsnet")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--worst", type=int, default=2)
    ap.add_argument("--no_panels", action="store_true")
    ap.add_argument("--dev", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.dev)
    ss = seeds(a.ds)
    t, px = table(a.ds, ss)
    out = ROOT / "qual_orthf" / a.ds
    out.mkdir(parents=True, exist_ok=True)
    res = {"ds": a.ds, "seeds": ss, "n_inst": len(t),
           "strata": strata(t, px, pol_stats(a.ds, dev), ss, np.random.default_rng(0))}
    for k, rows in res["strata"].items():
        print(k); [print("  ", round(r["lo"], 3), round(r["hi"], 3), r["n"], [round(x, 2) for x in r["ci"]]) for r in rows]
    if not a.no_panels:
        res["panels"] = panels(a.ds, pick(t, ss, a.top, a.worst), a.seed, dev, out)
    (ROOT / "qual_orthf" / f"{a.ds}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()


def section(root: Path):
    """Report section (read by report.py): strata table + panels of the full-label null_orthf vs RGB only."""
    import base64
    from polar.scripts.orth_report import ci_cell, esc
    o = ["<h2 id='orthf'>null_orthf はどこで効くか (全ラベル)</h2>"]
    for ds, dn in (("pgsnet", "RGBP-Glass"), ("zju", "ZJU-RGBP")):
        f = root / "qual_orthf" / f"{ds}.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        o.append(f"<h3>{dn} · 全ラベル, seed {', '.join(map(str, r['seeds']))} ({r['n_inst']} インスタンス)</h3>"
                 "<p>差 = null_orthf − RGB only の IoU (pt, 2段 bootstrap 95% CI). 各変数の四分位 (RGB の IoU のみ固定の区切り) で層別.</p>"
                 "<div class='tw'><table><tr><th>層別の変数</th><th>範囲</th><th>インスタンス数</th><th>RGB only の IoU</th><th>差</th></tr>")
        for name, rows in r["strata"].items():
            for j, x in enumerate(rows):
                lo, hi = (f"{x['lo']:.0f}", f"{x['hi']:.0f}") if "画素" in name else (f"{x['lo']:.3f}", f"{min(x['hi'], 1):.3f}")
                o.append(f"<tr><td>{esc(name) if j == 0 else ''}</td><td>{lo} – {hi}</td><td>{x['n']}</td><td>{x['rgb']:.1f}</td>"
                         f"{ci_cell(x['ci'])}</tr>")
        o.append("</table></div><p class='muted'>RGB の IoU による層は, 比較する seed 以外の RGB only モデルの平均で決めた (平均への回帰を避けるため). "
                 "DoLP は 3 色平均の偏光度. コントラスト = 領域内の平均 DoLP − 領域を 7 画素 (256 解像度) 膨らませた輪の平均 DoLP.</p>")
        cap = {"c": "強度画像", "p": "偏光 (色相 = 偏光角, 明度 = 偏光度)", "gt": "正解 + クリック"}
        for x in r.get("panels", []):
            o.append(f"<div class='qhead'><span class='why'>{esc(x['why'])}</span><span>画像 #{x['image']} · {x['n_inst']} インスタンス · "
                     f"seed 別の差 {' / '.join(f'{100 * v:+.1f}' for v in x['per_seed'])}</span><span class='nm'>{esc(x['name'])}</span></div><div class='qrow'>")
            for t in ("c", "p", "gt", "rgb", "null_orthf"):
                c = cap.get(t) or (f"RGB only <b>{100 * x['rgb']:.1f}</b>" if t == "rgb" else f"null_orthf <b>{100 * x['orthf']:.1f}</b>")
                src = "data:image/jpeg;base64," + base64.b64encode((root / "qual_orthf" / x["files"][t]).read_bytes()).decode()
                o.append(f"<figure><img loading='lazy' src='{src}' alt='{esc(t)}'><figcaption>{c}</figcaption></figure>")
            o.append("</div>")
        if r.get("panels"):
            o.append(f"<p class='muted'>予測は seed 0 のモデル. 数値は画像単位の IoU の seed 平均 ({len(r['seeds'])} seed). "
                     "「≫」は seed 平均の差が大きく, かつ 1 seed を除いて全 seed で正の画像. 選んだ例であり平均的な挙動ではない.</p>")
    return "".join(o)

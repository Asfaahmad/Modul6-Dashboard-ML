"""Grafik beranimasi untuk halaman Evaluasi (HTML/CSS + SVG, tanpa library tambahan).

Semua animasi berjalan sekali saat grafik muncul (batang tumbuh, angka menghitung naik, garis tergambar,
titik muncul per kelompok) dan otomatis mati kalau pengguna memilih "kurangi gerakan".
"""
import math

import numpy as np

from ui import parts as P

WARM, COOL, OK, BAD, SOFT = "#F6C177", "#8AB4F8", "#7FD3A8", "#F28B82", "#C3C9CF"
GROUP_COLORS = ["#F6C177", "#8AB4F8", "#F28B82", "#7FD3A8", "#B4A7F5"]

CSS = """<style>
@keyframes m6c-grow { from { transform: scaleX(0); } }
@keyframes m6c-growy { from { transform: scaleY(0); } }
@keyframes m6c-cell { from { opacity: 0; transform: scale(.4); } }
@keyframes m6c-slide { from { opacity: 0; transform: translateX(-24px); } }
.m6c-bar { height: 100%; border-radius: 99px; transform-origin: left; animation: m6c-grow 1.1s cubic-bezier(.2,.7,.2,1) both; }
.m6c-row { animation: m6c-slide .6s cubic-bezier(.2,.7,.2,1) both; }
.m6c-grid { display: grid; gap: 2px; }
.m6c-cell { border-radius: 3px; aspect-ratio: 1; animation: m6c-cell .5s cubic-bezier(.2,.7,.2,1.3) both; display: grid; place-items: center;
  font-size: 12px; font-variant-numeric: tabular-nums; color: #101418; }
.m6c-cell:hover { outline: 2px solid #fff; outline-offset: 1px; position: relative; z-index: 2; }
.m6c-vlab { writing-mode: vertical-rl; transform: rotate(180deg); white-space: nowrap; font-size: 9px; color: #9AA3AD; text-align: right; }
.m6c-legend { display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: 13px; color: #C3C9CF; }
.m6c-legend i { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; vertical-align: -1px; }
</style>"""


def _delay(s: float) -> str:
    return f"animation-delay:{s:.2f}s"


def compare_bars(rows: list[dict], metrics: list[tuple[str, str, str]]) -> str:
    """rows: [{"name": ..., "acc": 0.9, "f1": 0.8}], metrics: [(key, label, color)]. Batang tumbuh bergiliran."""
    legend = "".join(f'<span><i style="background:{c};border-radius:3px"></i>{l}</span>' for _, l, c in metrics)
    out = []
    for r, row in enumerate(rows):
        bars = ""
        for m, (key, label, color) in enumerate(metrics):
            v = row[key] * 100
            d = 0.15 + r * 0.18 + m * 0.08
            num = P.count(v).replace(f'style="--m6n:{int(v)}"', f'style="--m6n:{int(v)};{_delay(d)}"', 1)
            bars += (f'<div style="display:grid;grid-template-columns:minmax(0,1fr) 64px;gap:12px;align-items:center">'
                     f'<div style="height:12px;border-radius:99px;background:rgba(255,255,255,.06);overflow:hidden">'
                     f'<div class="m6c-bar" style="width:{max(v, 1):.1f}%;background:{color};{_delay(d)}"></div></div>'
                     f'<span style="font-variant-numeric:tabular-nums;text-align:right">{num}</span></div>')
        out.append(f'<div class="m6c-row" style="display:grid;grid-template-columns:minmax(0,190px) minmax(0,1fr);gap:8px 18px;align-items:center;'
                   f'padding:12px 0;border-bottom:1px solid rgba(255,255,255,.07);{_delay(r * 0.18)}">'
                   f'<span style="font-size:14px">{P.esc(row["name"])}</span><div style="display:flex;flex-direction:column;gap:6px">{bars}</div></div>')
    return (CSS + '<div class="m6-card" style="display:flex;flex-direction:column;gap:6px">'
            f'<div style="display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap"><span class="m6-k">Akurasi dan macro F1 pada data test</span>'
            f'<div class="m6c-legend">{legend}</div></div>{"".join(out)}</div>')


def group_bars(labels: list[str], series: list[tuple[str, list[float], str]], title: str) -> str:
    """Batang tegak berkelompok yang tumbuh dari bawah (dipakai untuk akurasi per kelompok suara)."""
    legend = "".join(f'<span><i style="background:{c};border-radius:3px"></i>{n}</span>' for n, _, c in series)
    cols = ""
    for g, lab in enumerate(labels):
        bars = ""
        for s, (name, vals, color) in enumerate(series):
            v = vals[g] * 100
            d = 0.2 + g * 0.12 + s * 0.06
            bars += (f'<div style="flex:1;display:flex;flex-direction:column;justify-content:flex-end;align-items:center;gap:4px;height:100%">'
                     f'<span style="font-size:12px;color:#C3C9CF;animation:m6-enter .5s both;{_delay(d + .5)}">{P.idn(v)}</span>'
                     f'<div style="width:100%;height:{v:.1f}%;border-radius:6px 6px 2px 2px;background:{color};transform-origin:bottom;'
                     f'animation:m6c-growy 1s cubic-bezier(.2,.7,.2,1) both;{_delay(d)}"></div></div>')
        cols += (f'<div style="flex:1;min-width:0;display:flex;flex-direction:column;gap:8px"><div style="height:170px;display:flex;gap:6px;align-items:flex-end">{bars}</div>'
                 f'<span style="font-size:12px;color:#9AA3AD;text-align:center">{P.esc(lab)}</span></div>')
    return (CSS + f'<div class="m6-card" style="display:flex;flex-direction:column;gap:14px"><div style="display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap">'
            f'<span class="m6-k">{P.esc(title)}</span><div class="m6c-legend">{legend}</div></div><div style="display:flex;gap:14px">{cols}</div></div>')


def heatmap(cm: np.ndarray, labels: list[str], title: str = "Confusion matrix (baris = label asli, kolom = tebakan)") -> str:
    """Confusion matrix sebagai grid sel yang muncul menyapu dari pojok kiri atas. Arahkan kursor ke sel untuk melihat angkanya."""
    n = len(cm)
    big = n > 12
    z = np.log1p(cm) / max(np.log1p(cm).max(), 1e-9)
    step = 0.9 / (2 * n) if big else 0.12
    cells = []
    for i in range(n):
        cells.append(f'<span style="font-size:{9 if big else 13}px;color:#C3C9CF;white-space:nowrap;align-self:center;text-align:right;'
                     f'overflow:hidden;text-overflow:ellipsis">{P.esc(labels[i])}</span>')
        for j in range(n):
            a = z[i, j]
            bg = f"rgba(246,193,119,{0.04 + 0.96 * a:.3f})" if i == j else (f"rgba(242,139,130,{0.12 + 0.88 * a:.3f})" if cm[i, j] else "rgba(255,255,255,.03)")
            txt = "" if big else str(int(cm[i, j]))
            col = "#101418" if a > .45 else "#E9ECEF"
            cells.append(f'<span class="m6c-cell" title="{P.esc(labels[i])} → {P.esc(labels[j])}: {int(cm[i, j])}" '
                         f'style="background:{bg};color:{col};{"aspect-ratio:auto;height:11px;" if big else "aspect-ratio:auto;height:72px;font-size:18px;"}{_delay(0.1 + (i + j) * step)}">{txt}</span>')
    foot = "<span></span>" + "".join(f'<span class="m6c-vlab" style="{"" if big else "writing-mode:horizontal-tb;transform:none;font-size:13px;text-align:center"}">{P.esc(l)}</span>'
                                     for l in labels)
    lab_w = 128 if big else 90
    gap = 1 if big else 4
    return (CSS + f'<div class="m6-card" style="display:flex;flex-direction:column;gap:12px"><span class="m6-k">{title}'
            + (" · arahkan kursor ke sel untuk melihat jumlahnya" if big else "") + '</span>'
            f'<div style="overflow-x:auto"><div class="m6c-grid" style="gap:{gap}px;grid-template-columns:{lab_w}px repeat({n},minmax({8 if big else 40}px,1fr));'
            f'min-width:{lab_w + n * (9 if big else 44)}px">{"".join(cells)}{foot}</div></div>'
            '<div class="m6c-legend"><span><i style="background:#F6C177"></i>benar (diagonal)</span><span><i style="background:#F28B82"></i>salah tebak</span>'
            '<span style="color:#9AA3AD">warna makin pekat = makin banyak (skala log)</span></div></div>')


def mistakes(pairs: list[tuple[str, str, int]]) -> str:
    if not pairs:
        return '<div class="m6-card"><span class="m6-k">Tidak ada salah tebak di data test.</span></div>'
    mx = max(n for *_, n in pairs)
    rows = "".join(
        f'<div class="m6c-row" style="display:flex;flex-direction:column;gap:6px;{_delay(0.2 + k * 0.12)}">'
        f'<div style="display:flex;justify-content:space-between;gap:10px"><span>{P.esc(a)} <span style="color:#9AA3AD">ditebak</span> {P.esc(b)}</span>'
        f'<span style="color:#F6C177;font-variant-numeric:tabular-nums">{n}×</span></div>'
        f'<div style="height:6px;border-radius:99px;background:rgba(255,255,255,.06);overflow:hidden">'
        f'<div class="m6c-bar" style="width:{100 * n / mx:.0f}%;background:#F28B82;{_delay(0.35 + k * 0.12)}"></div></div></div>'
        for k, (a, b, n) in enumerate(pairs))
    return CSS + f'<div class="m6-card" style="display:flex;flex-direction:column;gap:16px"><span class="m6-k">Kesalahan paling sering</span>{rows}</div>'


def curves(history: dict, title: str = "Kurva training") -> str:
    """Dua panel (accuracy & loss) yang garisnya tergambar dari kiri ke kanan."""
    W, H, pad_l, pad_b, pad_t, gap = 1000, 300, 46, 34, 30, 60
    pw = (W - 2 * pad_l - gap - 24) / 2
    ph = H - pad_b - pad_t
    css = ("@keyframes dr{from{stroke-dashoffset:1}}@keyframes fi{from{opacity:0}}"
           ".ln{fill:none;stroke-width:3;stroke-linecap:round;stroke-linejoin:round;stroke-dasharray:1;animation:dr 1.6s cubic-bezier(.4,.1,.2,1) both}"
           ".dt{animation:fi .4s both}.t{font:13px Inter,sans-serif;fill:#9AA3AD}.h{font:600 14px Inter,sans-serif;fill:#E9ECEF}"
           "@media (prefers-reduced-motion: reduce){.ln,.dt{animation:none}}")
    parts = []
    for p, (name, keys) in enumerate([("Accuracy", ["accuracy", "val_accuracy"]), ("Loss", ["loss", "val_loss"])]):
        x0 = pad_l + p * (pw + gap + pad_l)
        series = [(k, history[k]) for k in keys if k in history]
        if not series:
            continue
        ys = [v for _, s in series for v in s]
        lo, hi = (0.0, 1.0) if name == "Accuracy" else (0.0, max(ys) * 1.08)
        if name == "Accuracy":
            lo = max(0.0, math.floor(min(ys) * 10) / 10)
        n = max(len(s) for _, s in series)
        sx = lambda i: x0 + (pw * i / max(n - 1, 1))
        sy = lambda v: pad_t + ph - ph * (min(max(v, lo), hi) - lo) / (hi - lo or 1)
        parts.append(f'<text class="h" x="{x0}" y="18">{name}</text>')
        for t in range(5):
            v = lo + (hi - lo) * t / 4
            y = sy(v)
            parts.append(f'<line x1="{x0}" x2="{x0 + pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="rgba(255,255,255,.08)"/>'
                         f'<text class="t" x="{x0 - 8}" y="{y + 4:.1f}" text-anchor="end">{v:.2f}</text>')
        for t in range(0, n, max(1, n // 6)):
            parts.append(f'<text class="t" x="{sx(t):.1f}" y="{H - 10}" text-anchor="middle">{t + 1}</text>')
        for k, s in series:
            color = WARM if k.startswith("val") else COOL
            dash = "" if name == "Accuracy" else ' stroke-opacity=".9"'
            d = "M" + " L".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(s))
            delay = 0.2 + (0.25 if k.startswith("val") else 0) + p * 0.4
            parts.append(f'<path class="ln" pathLength="1" d="{d}" stroke="{color}"{dash} style="animation-delay:{delay:.2f}s"/>'
                         f'<circle class="dt" cx="{sx(len(s) - 1):.1f}" cy="{sy(s[-1]):.1f}" r="5" fill="{color}" style="animation-delay:{delay + 1.5:.2f}s"/>')
    svg = P.svg_img("".join(parts), W, H, css=css, style="width:100%;height:auto")
    legend = (f'<div class="m6c-legend"><span><i style="background:{COOL}"></i>train</span><span><i style="background:{WARM}"></i>validasi</span>'
              f'<span style="color:#9AA3AD">sumbu x = epoch</span></div>')
    return (CSS + f'<div class="m6-card" style="display:flex;flex-direction:column;gap:12px"><div style="display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap">'
            f'<span class="m6-k">{P.esc(title)}</span>{legend}</div>{svg}</div>')


def scatter(x, y, color_idx, wrong, names: list[str], colors: list[str], title: str, note: str) -> str:
    """Peta t-SNE: titik muncul kelompok demi kelompok, lalu lingkaran salah tebak berdenyut."""
    W, H, pad = 1000, 520, 24
    css = ("@keyframes pp{from{opacity:0;transform:scale(0)}}@keyframes pl{0%,100%{stroke-opacity:.9}50%{stroke-opacity:.25}}"
           ".p{transform-box:fill-box;transform-origin:center;animation:pp .5s cubic-bezier(.2,.7,.2,1.4) both}"
           ".w{fill:none;stroke:#fff;stroke-width:1.6;transform-box:fill-box;transform-origin:center;animation:pp .4s both,pl 2.4s ease-in-out infinite}"
           "@media (prefers-reduced-motion: reduce){.p,.w{animation:none}}")
    pts = []
    order = np.argsort(color_idx, kind="stable")
    for rank, i in enumerate(order):
        g = int(color_idx[i])
        cx, cy = pad + x[i] * (W - 2 * pad), pad + (1 - y[i]) * (H - 2 * pad)
        delay = 0.15 + g * 0.35 + (rank % 80) * 0.004
        pts.append(f'<circle class="p" cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="{colors[g]}" fill-opacity=".85" style="animation-delay:{delay:.2f}s"/>')
    end = 0.3 + len(names) * 0.35
    for i in np.where(wrong)[0]:
        cx, cy = pad + x[i] * (W - 2 * pad), pad + (1 - y[i]) * (H - 2 * pad)
        pts.append(f'<circle class="w" cx="{cx:.1f}" cy="{cy:.1f}" r="9" style="animation-delay:{end:.2f}s,{end + .4:.2f}s"/>')
    svg = P.svg_img("".join(pts), W, H, css=css, style="width:100%;height:auto")
    legend = "".join(f'<span><i style="background:{c}"></i>{P.esc(n)}</span>' for n, c in zip(names, colors))
    legend += '<span><i style="background:transparent;border:1.5px solid #fff"></i>salah tebak</span>'
    return (CSS + f'<div class="m6-card" style="display:flex;flex-direction:column;gap:12px"><div style="display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;align-items:baseline">'
            f'<span style="font-family:\'Inter Tight\',sans-serif;font-size:20px">{P.esc(title)}</span><span class="m6-k">{P.esc(note)}</span></div>'
            f'{svg}<div class="m6c-legend">{legend}</div></div>')

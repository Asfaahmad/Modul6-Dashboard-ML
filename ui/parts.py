"""Potongan HTML kecil yang dipakai berulang di dashboard (kartu, angka menghitung, label diacak, batang)."""
import base64
import hashlib
import html
import random
from pathlib import Path

ICON = {
    "home": '<path d="M4 11l8-7 8 7v8a1 1 0 0 1-1 1h-4v-6H9v6H5a1 1 0 0 1-1-1z"/>',
    "image": '<rect x="3.5" y="4.5" width="17" height="15" rx="2.5"/><circle cx="9" cy="10" r="1.8"/><path d="M4 17l5-4.5 4 3 3-2.5 4 3.5"/>',
    "text": '<path d="M5 6h14M5 10h14M5 14h9M5 18h6"/>',
    "table": '<rect x="3.5" y="4.5" width="17" height="15" rx="2.5"/><path d="M3.5 10h17M3.5 15h17M10 4.5v15"/>',
    "pen": '<path d="M15.5 4.5l4 4L9 19H5v-4z"/><path d="M13 7l4 4"/>',
    "wave": '<path d="M3 12h2M7 8v8M11 5v14M15 9v6M19 7v10M21 12h0"/>',
    "chart": '<path d="M4 20V4M4 20h16"/><path d="M8 16v-4M12 16V8M16 16v-6"/>',
}
ARROW = ('<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
         'stroke-linecap="round" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6"/></svg>')
GLYPH = "ABCDEFGHKMNPRSTUVXZ#%&*?0123456789"


def svg_img(inner: str, w: int, h: int, view: str | None = None, css: str = "", style: str = "", alt: str = "") -> str:
    """SVG sebagai <img> data-URI. st.html/st.markdown membuang tag <svg>, tapi <img> tetap tampil (animasi CSS di dalamnya ikut jalan)."""
    doc = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="{view or f"0 0 {w} {h}"}">'
           + (f"<style>{css}</style>" if css else "") + inner + "</svg>")
    uri = "data:image/svg+xml;base64," + base64.b64encode(doc.encode()).decode()
    hidden = "" if alt else ' aria-hidden="true"'
    return f'<img src="{uri}" width="{w}" height="{h}" alt="{alt}" style="display:block;{style}"{hidden}>'


def svg(name: str, size: int = 16, color: str = "#C3C9CF") -> str:
    inner = f'<g fill="none" stroke="{color}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">{ICON[name]}</g>'
    return svg_img(inner, size, size, "0 0 24 24")


def esc(s) -> str:
    return html.escape(str(s))


def idn(x: float, d: int = 1) -> str:
    """Format angka gaya Indonesia: 89.0 -> '89,0'."""
    return f"{x:,.{d}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def count(value: float, d: int = 1, suffix: str = "%") -> str:
    """Angka yang menghitung naik dari 0 (bagian bulat dianimasikan, desimal tetap)."""
    whole = int(value)
    dec = f",{idn(value, d).split(',')[1]}" if d else ""
    return f'<span class="m6-cnt" style="--m6n:{whole}"></span>{dec}{suffix}'


def scramble(label: str) -> str:
    """Label muncul dengan huruf acak yang terkunci satu per satu."""
    key = "s" + hashlib.md5(label.encode()).hexdigest()[:8]
    rnd = random.Random(key)
    n = 9
    frames = []
    for k in range(n):
        locked = int(len(label) * k / n)
        s = label[:locked] + "".join(rnd.choice(GLYPH) for _ in label[locked:])
        frames.append(f'{k * 100 // n}%{{content:"{s}"}}')
    safe = label.replace('"', '\\"')
    css = (f'<style>.{key}::after{{content:"{safe}";animation:{key} .9s steps(1) both}}'
           f'@keyframes {key}{{{"".join(frames)}100%{{content:"{safe}"}}}}'
           f'@media (prefers-reduced-motion: reduce){{.{key}::after{{animation:none}}}}</style>')
    return f'{css}<span class="m6-sr">{esc(label)}</span><span aria-hidden="true" class="m6-lock {key}"></span>'


def bar(label: str, pct: float, color: str, value: str | None = None, bold: bool = False, animate: bool = True) -> str:
    val = value if value is not None else (count(pct) if animate else f"{idn(pct)}%")
    w = 600 if bold else 400
    return (f'<div style="display:flex;flex-direction:column;gap:6px"><div style="display:flex;justify-content:space-between;font-size:13px">'
            f'<span style="font-weight:{w}">{esc(label)}</span><span style="color:#C3C9CF">{val}</span></div>'
            f'<div class="m6-track"><div class="m6-fill" style="width:{max(pct, 0.6):.1f}%;background:{color}"></div></div></div>')


def hero(kicker: str, title: str, lead: str, rec: bool = False) -> str:
    cls = "m6-ttl m6-rec" if rec else "m6-ttl"
    return f'<div class="m6-hero"><div class="m6-k">{kicker}</div><h1 class="{cls}">{title}</h1><p class="m6-lead">{lead}</p></div>'


def ring(pct: float, icon: str, size: int = 34) -> str:
    return (f'<span style="position:relative;flex:0 0 {size}px;width:{size}px;height:{size}px;border-radius:50%;display:grid;place-items:center;'
            f'background:conic-gradient(#F6C177 {pct}%,rgba(255,255,255,0.14) 0)"><span style="position:absolute;inset:{max(2.5, size / 18):.1f}px;'
            f'border-radius:50%;background:#13171B"></span><span style="position:relative;display:grid;place-items:center;color:#C3C9CF">'
            f'{svg(icon, int(size * 0.45))}</span></span>')


def data_uri(path: Path, size: int | None = None) -> str:
    if size:
        from PIL import Image
        import io
        im = Image.open(path).convert("RGB").resize((size, size))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=82)
        raw = buf.getvalue()
    else:
        raw = Path(path).read_bytes()
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode()


def human_size(n: int) -> str:
    if n >= 1024 ** 2:
        return f"{idn(n / 1024 ** 2)} MB"
    return f"{n / 1024:.0f} KB"


def human_params(n: int) -> str:
    if n >= 1e6:
        return f"{idn(n / 1e6, 2)} jt"
    return f"{n / 1e3:.0f} rb"

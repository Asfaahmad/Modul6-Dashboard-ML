"""Dashboard Modul 6 — deployment model Modul 5 (gambar, teks, tabular) + model tambahan (tebak suara lingkungan, ESC-50).

Asfa Ahmad — 202310370311203 — Praktikum Machine Learning, Informatika UMM
Jalankan: pdm run streamlit run streamlit_app.py
"""
import random
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

from core import inference as inf
from ui import parts as P
from ui.style import BAD, COOL, CSS, INK, LINE, MUTED, OK, SOFT, WARM

st.set_page_config(page_title="Dashboard ML Modul 6 · Asfa Ahmad", page_icon=":material/neurology:", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)

SAMPLES = sorted((inf.MODEL_DIR / "image" / "samples").glob("*.jpg"))
IMG_NAMES = {"rock": "Batu", "paper": "Kertas", "scissors": "Gunting"}
SENT_NAMES = {"positive": "Positif", "neutral": "Netral", "negative": "Negatif"}
SENT_COLORS = {"positive": OK, "neutral": SOFT, "negative": BAD}
UMBRELLA_D = "M20 90 Q110 -20 200 90 Q175 70 155 90 Q132 70 110 90 Q88 70 65 90 Q45 70 20 90 Z M110 90 V160 Q110 178 92 175"


def draw_css(sec: float) -> str:
    return ("@keyframes draw{0%{stroke-dashoffset:600}45%,70%{stroke-dashoffset:0}100%{stroke-dashoffset:-600}}"
            f".d{{stroke-dasharray:600;animation:draw {sec}s ease-in-out infinite}}"
            "@media (prefers-reduced-motion: reduce){.d{animation:none;stroke-dasharray:none}}")


def umbrella(w: int, h: int, stroke: int) -> str:
    path = (f'<path class="d" d="{UMBRELLA_D}" fill="none" stroke="#101418" stroke-width="{stroke}" '
            'stroke-linecap="round" stroke-linejoin="round"/>')
    return P.svg_img(path, w, h, "0 0 220 190", draw_css(5))


# ================================================================ data & model (cache)
@st.cache_data
def meta(task: str) -> dict:
    return inf.load_meta(task)


@st.cache_resource(show_spinner="Menyiapkan model… pertama kali butuh beberapa detik, setelah itu langsung cepat.")
def warm(name: str):
    return {"image": inf.image_model, "text": inf.text_session, "tabular": inf.tabular_model,
            "sound": inf.sound_model}[name]()


@st.cache_data
def model_facts(task: str) -> dict:
    """Fakta yang diukur langsung dari file model: jumlah parameter & ukuran file."""
    size = P.human_size(inf.model_files_size(task))
    if task == "text":
        params = "±125 jt"          # RoBERTa-base (ONNX tidak menyimpan hitungan parameter)
    elif task == "sound":           # SavedModel YAMNet + classifier: hitung dari variabelnya
        params = P.human_params(inf.sound_param_count())
    else:
        params = P.human_params(warm(task).count_params())
    return {"params": params, "size": size}


@st.cache_data
def img_uri(i: int, size: int | None = None) -> str:
    return P.data_uri(SAMPLES[i], size)


@st.cache_resource
def _warmed() -> set:
    return set()


def timed(task: str, fn, *a):
    if task not in _warmed():          # panggilan pertama TensorFlow/ONNX selalu lambat (kompilasi graf), jadi tidak diukur
        fn(*a)
        _warmed().add(task)
    t0 = time.perf_counter()
    out = fn(*a)
    st.session_state[f"ms_{task}"] = (time.perf_counter() - t0) * 1000
    return out


def n_test(task: str) -> int:
    return int(np.array(meta(task)["confusion_matrix"]).sum())


# ================================================================ potongan tampilan
def html(s: str):
    """Blok HTML. Blok yang isinya hanya <style> lewat st.markdown, karena st.html tidak selalu menerapkannya."""
    if s.strip().startswith("<style>") and s.strip().endswith("</style>"):
        st.markdown(s, unsafe_allow_html=True)
    else:
        st.html(s)


def background(kind: str):
    if kind == "home":
        inner = ('<div class="m6-blob" style="width:620px;height:620px;right:-120px;top:-200px;background:#F6C177;opacity:.2;animation:m6-drift1 16s ease-in-out infinite"></div>'
                 '<div class="m6-blob" style="width:560px;height:560px;left:25%;bottom:-260px;background:#8AB4F8;opacity:.16;animation:m6-drift2 19s ease-in-out infinite"></div>')
    elif kind == "image":
        inner = '<div class="m6-dots"></div><div class="m6-sweepbg"></div>'
    elif kind == "text":
        words = ["puas", "kecewa", "mantap", "rusak", "biasa", "awet", "lambat", "bagus"]
        inner = "".join(f'<span class="m6-word" style="left:{22 + i * 10}%;font-size:{20 + (i % 3) * 4}px;animation-delay:-{i * 1.6:.1f}s">{w}</span>'
                        for i, w in enumerate(words))
    elif kind == "tabular":
        inner = ('<div style="position:absolute;left:0;right:0;bottom:0;height:32%;display:flex;gap:10px;align-items:flex-end;padding:0 20px;opacity:.55">'
                 + "".join(f'<div class="m6-col" style="height:{40 + (i * 37) % 60}%;animation-delay:-{(i * 0.37) % 3.2:.2f}s"></div>' for i in range(28))
                 + "</div>")
    elif kind == "sound":
        rings = "".join(f'<span class="m6-ring" style="animation-delay:-{k * 1.2:.1f}s"></span>' for k in range(5))
        bars = "".join(f'<i class="m6-eqbar" style="height:{14 + (k * 37) % 70}%;animation-delay:-{(k * .23) % 2.4:.2f}s"></i>' for k in range(48))
        inner = (f'<div class="m6-dots" style="background-size:26px 26px"></div><div style="position:absolute;right:6%;top:18%">{rings}</div>'
                 f'<div style="position:absolute;left:0;right:0;bottom:0;height:22%;display:flex;gap:6px;align-items:flex-end;padding:0 18px;opacity:.16">{bars}</div>')
    else:  # evaluasi
        inner = ('<div style="position:absolute;inset:0;display:grid;grid-template-columns:repeat(10,minmax(0,1fr));grid-template-rows:repeat(6,minmax(0,1fr));gap:14px;padding:14px">'
                 + "".join(f'<div class="m6-hc" style="animation-delay:-{(i * 0.73) % 4:.2f}s"></div>' for i in range(60)) + "</div>")
    html(f'<div class="m6-bg" aria-hidden="true"><div class="grid-lines"></div>{inner}</div>')


def chart_layout(fig, height, **kw):
    kw.setdefault("margin", dict(l=8, r=8, t=36, b=8))
    fig.update_layout(height=height, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Inter", color=INK), **kw)
    fig.update_xaxes(gridcolor=LINE, zerolinecolor=LINE)
    fig.update_yaxes(gridcolor=LINE, zerolinecolor=LINE)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def id_card(target, task: str, name: str, sub: str, tags: list[str], acc: float, delta: str | None = None):
    """Kartu identitas model. Diisi di akhir halaman supaya waktu prediksi yang tampil adalah hasil ukur terbaru."""
    f = model_facts(task)
    ms = st.session_state.get(f"ms_{task}")
    ms_txt = f"{ms:.0f} ms" if ms else "belum diukur"
    chips = f'<span class="m6-chip m6-live"><span class="m6-dot"></span>aktif</span>'
    if delta:
        chips += f'<span class="m6-chip m6-delta">▲ {delta}</span>'
    tag_html = "".join(f'<span class="m6-tag">{P.esc(t)}</span>' for t in tags)
    stats = "".join(f'<div style="display:flex;flex-direction:column;gap:4px;padding:0 18px;border-left:1px solid rgba(255,255,255,0.1)">'
                    f'<span class="m6-k">{k}</span><span class="m6-big" style="font-size:22px">{v}</span></div>'
                    for k, v in [("Parameter", f["params"]), ("Ukuran file", f["size"]), ("Waktu prediksi terakhir", ms_txt),
                                 ("Akurasi test", P.idn(acc * 100) + "%")])
    target.html(f'''<div class="m6-card" style="display:flex;flex-wrap:wrap;gap:18px 10px;align-items:center">
<div style="flex:1 1 280px;display:flex;flex-direction:column;gap:8px"><div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
<span style="font-family:'Inter Tight',sans-serif;font-size:22px">{name}</span>{chips}</div><span class="m6-k">{sub}</span>
<div style="display:flex;gap:6px;flex-wrap:wrap">{tag_html}</div></div>
<div style="display:flex;flex-wrap:wrap;gap:12px 0">{stats}</div></div>''')


def how_it_works(steps: list[tuple[str, str]]):
    parts = []
    for k, (a, b) in enumerate(steps):
        parts.append(f'<div style="flex:1 1 0;min-width:0;display:flex;flex-direction:column;gap:8px;padding:16px;border-radius:16px;'
                     f'border:1px solid rgba(255,255,255,.1);background:rgba(255,255,255,.02)"><span class="m6-snum">{k + 1}</span>'
                     f'<span style="font-weight:600;font-size:16px">{a}</span><span class="m6-k" style="line-height:1.5;font-size:13px">{b}</span></div>')
        if k < len(steps) - 1:
            parts.append('<span class="m6-hide-sm" style="flex:0 0 46px;align-self:center;height:2px;background:rgba(246,193,119,.3);'
                         'position:relative;overflow:hidden"><span class="m6-pkt" style="animation-duration:1.6s;width:8px;height:8px;top:-3px"></span></span>')
    html('<div class="m6-card" style="display:flex;flex-direction:column;gap:16px"><span class="m6-k">Alur dari input sampai hasil</span>'
         f'<div style="display:flex;flex-wrap:wrap;gap:10px 0">{"".join(parts)}</div></div>')


def performance(task: str, tiles: list[tuple[str, str]], f1_names: dict | None = None, top: int | None = None):
    m = meta(task)
    rep = {k: v for k, v in m["report"].items() if isinstance(v, dict) and "avg" not in k}
    items = [((f1_names or {}).get(k, k), v["f1-score"]) for k, v in rep.items()]
    title = "F1-score per kelas (data test)"
    if top:
        items = sorted(items, key=lambda kv: -kv[1])
        if len(items) > top:
            items = items[:top // 2] + items[-(top // 2):]
            title = f"F1-score: {top // 2} kelas terbaik dan {top // 2} tersulit (data test)"
    tiles_html = "".join(f'<div class="m6-card"><div class="m6-k">{k}</div><div class="m6-big" style="font-size:32px">{v}</div></div>' for k, v in tiles)
    bars = "".join(P.bar(n, v * 100, WARM, value=P.idn(v, 3)) for n, v in items)
    html(f'<div style="display:flex;flex-direction:column;gap:14px"><div class="m6-grid" style="--cols:{len(tiles)}">{tiles_html}</div>'
         f'<div class="m6-card" style="display:flex;flex-direction:column;gap:12px"><span class="m6-k">{title}</span>{bars}</div>'
         '<span class="m6-k">Kurva training, confusion matrix, dan laporan lengkap ada di halaman Evaluasi.</span></div>')


# ================================================================ navigasi (sidebar + menu atas HP)
NAV = [("home", "Beranda", ":material/home:"), ("gambar", "Gambar", ":material/image:"), ("teks", "Teks", ":material/notes:"),
       ("tabular", "Tabular", ":material/table_chart:"), ("suara", "Tebak Suara", ":material/graphic_eq:"),
       ("evaluasi", "Evaluasi", ":material/bar_chart:")]


def pill_nav(current: str):
    """Navigasi melayang di tengah atas (pengganti sidebar): logo ke etalase, nama halaman, menu cepat."""
    crumb = "Pilih model" if current == "home" else dict((k, l) for k, l, _ in NAV)[current]
    with st.container(key="pill", horizontal=True, vertical_alignment="center", gap="small"):
        st.page_link(PAGES["home"], label="Dashboard ML", icon=":material/neurology:")
        st.html(f'<span class="m6-crumb">{crumb}</span>')
        with st.popover("", icon=":material/apps:"):
            for key, label, icon in NAV:
                st.page_link(PAGES[key], label=label, icon=icon)


def esc_to_home():
    """Tombol Esc di halaman model membawa kembali ke etalase."""
    _hotkeys(key="hotkeys", default=None)


def chrome(current: str, bg: str):
    """Pil navigasi atas, latar animasi halaman, dan pintasan Esc."""
    pill_nav(current)
    background(bg)
    if current != "home":
        with st.container(key="backbtn"):
            st.page_link(PAGES["home"], label="Kembali", icon=":material/arrow_back:")
        esc_to_home()


# ================================================================ intro
def intro():
    title = "Empat model, satu dashboard"
    k, words = 0, []
    for w in title.split(" "):
        letters = ""
        for ch in w:
            letters += f'<span class="ltr" style="animation-delay:{0.2 + k * 0.035:.2f}s">{ch}</span>'
            k += 1
        k += 1
        words.append(f'<span style="white-space:nowrap;display:inline-block">{letters}</span>')
    ins = [("image", "foto tangan"), ("text", "ulasan produk"), ("table", "data orang"), ("wave", "suara sekitar")]
    outs = [("Gunting", "99,4%", OK), ("Negatif", "86,7%", BAD), ("&gt; $50K", "72%", WARM), ("Sirene!", "96%", OK)]
    in_rows = "".join(f'<div class="irow" style="animation-delay:{1.1 + i * .15:.2f}s"><span class="ichip">{P.svg(ic)}<span>{t}</span></span>'
                      f'<span class="wire"><span class="wdot" style="animation-delay:{1.6 + i * .25:.2f}s"></span></span></div>' for i, (ic, t) in enumerate(ins))
    out_rows = "".join(f'<div class="irow" style="animation-delay:{3 + i * .2:.2f}s"><span class="wire"><span class="wdot" style="animation-delay:{2.8 + i * .2:.2f}s"></span></span>'
                       f'<span class="ichip"><b style="color:{c}">{l}</b><span style="color:#9AA3AD">{p}</span></span></div>' for i, (l, p, c) in enumerate(outs))
    nodes, lines = [], []
    for li, n in enumerate([3, 5, 5, 3]):
        for j in range(n):
            nodes.append((30 + li * 67, 110 + (j - (n - 1) / 2) * 38, li))
    for x1, y1, l1 in nodes:
        for x2, y2, l2 in nodes:
            if l2 == l1 + 1:
                lines.append(f'<line x1="{x1}" y1="{y1:.0f}" x2="{x2}" y2="{y2:.0f}" stroke="rgba(246,193,119,0.18)" stroke-width="1"/>')
    circles = "".join(f'<circle class="node" cx="{x}" cy="{y:.0f}" r="6" style="animation-delay:{1.9 + l * .3 + i * .05:.2f}s"/>'
                      for i, (x, y, l) in enumerate(nodes))
    net_css = ("@keyframes node{0%{fill:#1A1F24}40%{fill:#F6C177}100%{fill:#3A3326}}@keyframes nodepulse{50%{fill:#F6C177}}"
               ".node{fill:#1A1F24;stroke:rgba(246,193,119,.5);stroke-width:1.5;animation:node 1.4s ease-out both,nodepulse 2.4s ease-in-out 4s infinite}")
    net_img = P.svg_img("".join(lines) + circles, 260, 220, css=net_css)
    html(f'''<style>
.m6-opener {{ position: fixed; inset: 0; z-index: 1000000; overflow-y: auto; box-sizing: border-box; padding: 56px 24px 140px; display: flex;
  flex-direction: column; align-items: center; justify-content: center; gap: 30px; background: #0B0E11; color: #E9ECEF; }}
.m6-opener .horizon {{ position: absolute; left: -20%; right: -20%; bottom: -55%; height: 90%; border-radius: 50%;
  background: radial-gradient(closest-side, rgba(246,193,119,.35), rgba(246,193,119,.08) 60%, transparent); filter: blur(10px); animation: hz 6s ease-in-out infinite alternate; }}
@keyframes hz {{ to {{ transform: translateY(-30px) scale(1.04); }} }}
.m6-opener h1 {{ margin: 0; font-family: 'Inter Tight', sans-serif; font-weight: 300; font-size: clamp(38px, 6vw, 64px); line-height: 1.05; color: #E9ECEF;
  display: flex; flex-wrap: wrap; justify-content: center; column-gap: .28em; }}
@keyframes ltr {{ from {{ opacity: 0; transform: translateY(24px); filter: blur(8px); }} }}
.m6-opener .ltr {{ display: inline-block; animation: ltr .7s cubic-bezier(.2,.7,.2,1) both; }}
.m6-opener .fade {{ animation: m6-enter .7s cubic-bezier(.2,.7,.2,1) both; position: relative; }}
.m6-opener .flow {{ position: relative; display: grid; grid-template-columns: minmax(0,1fr) 260px minmax(0,1fr); align-items: center; width: min(980px, 100%); }}
.m6-opener .fcol {{ display: flex; flex-direction: column; gap: 18px; }}
.m6-opener .irow {{ display: flex; align-items: center; animation: m6-enter .6s cubic-bezier(.2,.7,.2,1) both; }}
.m6-opener .ichip {{ flex: 0 0 auto; display: inline-flex; align-items: center; gap: 8px; padding: 9px 14px; border-radius: 999px;
  border: 1px solid rgba(255,255,255,.16); background: rgba(255,255,255,.04); font-size: 14px; }}
.m6-opener .wire {{ flex: 1; height: 1px; background: rgba(246,193,119,.25); position: relative; min-width: 30px; }}
@keyframes wdot {{ 0% {{ left: 0; opacity: 0; }} 10%, 90% {{ opacity: 1; }} 100% {{ left: 100%; opacity: 0; }} }}
.m6-opener .wdot {{ position: absolute; top: -3px; width: 7px; height: 7px; border-radius: 50%; background: #F6C177; box-shadow: 0 0 10px #F6C177;
  animation: wdot 1.6s linear infinite both; }}
@keyframes node {{ 0% {{ fill: #1A1F24; }} 40% {{ fill: #F6C177; }} 100% {{ fill: #3A3326; }} }}
@keyframes nodepulse {{ 50% {{ fill: #F6C177; }} }}
.m6-opener .node {{ fill: #1A1F24; stroke: rgba(246,193,119,.5); stroke-width: 1.5; animation: node 1.4s ease-out both, nodepulse 2.4s ease-in-out 4s infinite; }}
.st-key-intro_btns {{ position: fixed; z-index: 1000001; left: 50%; bottom: 7vh; transform: translateX(-50%); width: min(460px, 92vw);
  animation: m6-enter .7s cubic-bezier(.2,.7,.2,1) 4.3s both; }}
@media (max-width: 760px) {{ .m6-opener .flow {{ grid-template-columns: 1fr; gap: 18px; }} .m6-opener .wire {{ display: none; }}
  .m6-opener .fcol {{ flex-direction: row; flex-wrap: wrap; justify-content: center; gap: 8px; }} .m6-opener {{ justify-content: flex-start; }} }}
</style>
<section class="m6-opener" aria-label="Pembuka">
<div class="horizon" aria-hidden="true"></div>
<div class="fade" style="display:flex;flex-direction:column;align-items:center;gap:14px;text-align:center;animation-delay:.1s">
<span style="color:#9AA3AD;font-size:13px">Modul 6 · Asfa Ahmad · 202310370311203</span><h1>{"".join(words)}</h1>
<p style="margin:0;max-width:560px;color:#C3C9CF;line-height:1.6">Masukkan sesuatu, model menebaknya. Begini cara kerjanya:</p></div>
<div class="flow"><div class="fcol">{in_rows}</div>
<div class="fade" style="display:flex;flex-direction:column;align-items:center;gap:6px;animation-delay:1.6s">
{net_img}
<span style="color:#9AA3AD;font-size:12px">4 model jaringan saraf</span></div>
<div class="fcol">{out_rows}</div></div>
<p class="fade" style="margin:0;max-width:620px;text-align:center;font-size:17px;line-height:1.6;animation-delay:3.9s">Web ini menjalankan model dari Modul 5
ditambah satu model baru, langsung di browser. Coba sendiri, lalu lihat seberapa akurat tiap model.</p>
</section>''')
    with st.container(key="intro_btns"):
        a, b = st.columns(2)
        if a.button("Masuk ke dashboard", type="primary", width="stretch"):
            st.session_state.intro_done = True
            st.rerun()
        if b.button("Lewati intro", width="stretch"):
            st.session_state.intro_done = True
            st.rerun()


# ================================================================ beranda
QUICK = [("Kecewa", "the keyboard stopped working after two days"),
         ("Puas", "great sound and it fits my hand perfectly, love it"),
         ("Datar", "the laptop stand arrived, it is a laptop stand")]


def _quick_user_change():
    st.session_state.quick_demo = False


@st.fragment(run_every=3)
def quick_try():
    names = [n for n, _ in QUICK]
    demo = st.session_state.get("quick_demo", True)
    if demo:
        i = (st.session_state.get("quick_i", -1) + 1) % len(QUICK)
        st.session_state.quick_i = i
        st.session_state.quick_pick = names[i]
        st.session_state.quick_txt = QUICK[i][1]
    with st.container(key="quick_demo" if demo else "quick_live"):
        head, pills = st.columns([1.2, 1], vertical_alignment="center")
        with head:
            note = ('<span style="color:#F6C177;font-size:12px">Demo otomatis berjalan · klik pilihan untuk mencoba sendiri</span>' if demo
                    else '<span class="m6-k">Model teks menebak setiap kali ulasan berubah</span>')
            html(f'<div style="display:flex;flex-direction:column;gap:4px"><span style="font-family:\'Inter Tight\',sans-serif;font-size:20px">'
                 f'Coba cepat model teks</span>{note}</div>')
        with pills:
            pick = st.pills("Contoh", names, key="quick_pick", label_visibility="collapsed", on_change=_quick_user_change)
            if pick and not demo and st.session_state.get("quick_last") != pick:
                st.session_state.quick_txt = dict(QUICK)[pick]
            st.session_state.quick_last = pick
        c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
        with c1:
            text = st.text_input("Ulasan (bahasa Inggris)", key="quick_txt", on_change=_quick_user_change)
        with c2:
            if text.strip():
                warm("text")
                p = timed("text", inf.predict_text, text)
                lab = max(p, key=p.get)
                col = SENT_COLORS[lab]
                html(f'<div style="display:flex;flex-direction:column;gap:6px"><span class="m6-k">Hasil</span>'
                     f'<span style="align-self:flex-start;border-radius:999px;padding:8px 14px;background:{col}22;color:{col};font-weight:600">'
                     f'{SENT_NAMES[lab]} · {P.idn(p[lab] * 100)}%</span></div>')


def showcase_items() -> list[dict]:
    hand = img_uri(6, 420)
    rows = "".join(f'<div style="display:flex;justify-content:space-between;padding:7px 0;border-bottom:1px solid #DCD6CE"><span style="color:#5A6169">{a}</span><span>{b}</span></div>'
                   for a, b in [("Umur", "38"), ("Pendidikan", "13 th"), ("Jam kerja", "50 / minggu"), ("Status", "Menikah")])
    cells = "".join(f'<span style="aspect-ratio:1;border-radius:4px;background:rgba(242,139,130,{0.95 if r == c else (0.35 if (r * 7 + c * 3) % 11 == 0 else 0.08)})"></span>'
                    for r in range(6) for c in range(6))
    shadow = "box-shadow:0 30px 60px rgba(0,0,0,0.45)"
    objs = [
        f'<div class="o" style="width:300px;height:230px;border-radius:22px;overflow:hidden;background:#fff;{shadow};transform:rotate(-4deg)"><img src="{hand}" alt="" style="width:100%;height:100%;object-fit:cover"></div>',
        f'<div class="o" style="width:300px;box-sizing:border-box;padding:22px;border-radius:22px;background:#F4F1EC;color:#101418;{shadow};transform:rotate(3deg);display:flex;flex-direction:column;gap:14px;text-align:left">'
        '<span style="font-size:13px;color:#5A6169">Ulasan · keyboard</span><span style="font-size:19px;line-height:1.35">“the keyboard stopped working after two days”</span>'
        '<span style="align-self:flex-start;border-radius:999px;padding:5px 12px;background:#F28B82;font-size:13px;font-weight:600">Negatif 86,7%</span></div>',
        f'<div class="o" style="width:290px;box-sizing:border-box;padding:20px 22px;border-radius:22px;background:#EEF2F7;color:#101418;{shadow};transform:rotate(-2deg);font-size:14px;text-align:left">{rows}'
        '<div style="margin-top:14px;display:flex;justify-content:space-between;align-items:baseline"><span style="color:#5A6169">Peluang &gt; $50K</span>'
        '<span style="font-family:\'Inter Tight\',sans-serif;font-size:34px;font-weight:300">72%</span></div></div>',
        f'<div class="o" style="width:290px;box-sizing:border-box;padding:20px 22px;border-radius:22px;background:#F4F1EC;color:#101418;{shadow};transform:rotate(4deg);display:flex;flex-direction:column;gap:14px;text-align:left">'
        '<span style="font-size:13px;color:#5A6169">Rekaman · 5 detik</span><div style="display:flex;align-items:center;gap:3px;height:70px">'
        + "".join(f'<i class="wv" style="height:{12 + (k * 41) % 58}px;animation-delay:-{k * .09:.2f}s"></i>' for k in range(26)) +
        '</div><span style="align-self:flex-start;border-radius:999px;padding:5px 12px;background:#7FD3A8;font-size:13px;font-weight:600">Sirene 96%</span></div>',
        f'<div class="o" style="width:260px;box-sizing:border-box;padding:18px;border-radius:22px;background:#1A1F24;border:1px solid rgba(255,255,255,0.14);{shadow};transform:rotate(-3deg);display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:5px">{cells}</div>',
    ]
    acc = {t: P.idn(meta(t)["test_accuracy"] * 100) + "%" for t in ["image", "text", "tabular", "sound"]}
    total = P.idn(sum(n_test(t) for t in ["image", "text", "tabular", "sound"]), 0)
    spec = [("gambar", "GAMBAR", "Gambar", "MobileNetV2", "Batu, gunting, kertas", f"Model Modul 5 · akurasi {acc['image']}", "m5", "#3A3220", "rgba(246,193,119,0.45)"),
            ("teks", "TEKS", "Teks", "RoBERTa", "Sentimen ulasan produk", f"Model Modul 5 · akurasi {acc['text']}", "m5", "#1F3329", "rgba(127,211,168,0.42)"),
            ("tabular", "TABULAR", "Tabular", "FT-Transformer", "Pendapatan di atas $50K?", f"Model Modul 5 · akurasi {acc['tabular']}", "m5", "#1E2A3D", "rgba(138,180,248,0.42)"),
            ("suara", "SUARA", "Tebak Suara", "YAMNet + classifier", "50 suara lingkungan", f"Model tambahan · akurasi {acc['sound']}", "extra", "#2B2238", "rgba(180,167,245,0.45)"),
            ("evaluasi", "EVALUASI", "Evaluasi", "Evaluasi", "Bandingkan semua model", f"Analisis · {total} data test", "eval", "#33221F", "rgba(242,139,130,0.4)")]
    return [dict(key=k, ghost=g, label=l, name=n, sub=sb, note=no, cat=c, bg=bg, glow=gl, obj=o, deco=d)
            for (k, g, l, n, sb, no, c, bg, gl), o, d in zip(spec, objs, showcase_backgrounds())]


def showcase_backgrounds() -> list[str]:
    """Hiasan latar beranimasi di etalase, satu per model (gambar & animasi CSS)."""
    import random as _r
    rnd = _r.Random(7)
    # Gambar: foto tangan contoh melayang + garis pindai
    hands = "".join(
        f'<img src="{img_uri(i, 160)}" alt="" class="fl" style="left:{x}%;top:{y}%;width:{w}px;transform:rotate({r}deg);animation-delay:-{d}s;animation-duration:{dur}s">'
        for i, x, y, w, r, d, dur in [(0, 6, 14, 120, -10, 0, 14), (3, 78, 10, 110, 8, 3, 16), (6, 84, 62, 130, -6, 6, 13),
                                      (1, 10, 64, 100, 12, 2, 17), (4, 60, 72, 90, -14, 5, 15), (7, 30, 6, 86, 6, 8, 18)])
    gambar = f'<div class="dots"></div>{hands}<div class="scanbg"></div>'
    # Teks: potongan ulasan & label sentimen yang naik pelan
    snippets = [("great sound, love it", "Positif", "#7FD3A8"), ("stopped working", "Negatif", "#F28B82"), ("it is a stand", "Netral", "#C3C9CF"),
                ("battery lasts long", "Positif", "#7FD3A8"), ("feels cheap", "Negatif", "#F28B82"), ("arrived on time", "Netral", "#C3C9CF"),
                ("perfect for gaming", "Positif", "#7FD3A8"), ("too loud", "Negatif", "#F28B82")]
    teks = "".join(f'<div class="rv" style="left:{4 + k * 12}%;animation-delay:-{k * 2.1:.1f}s;animation-duration:{15 + (k % 3) * 3}s">'
                   f'<span>“{t}”</span><b style="color:{c}">{lab}</b></div>' for k, (t, lab, c) in enumerate(snippets))
    # Tabular: batang data naik-turun + angka melayang
    bars = "".join(f'<i style="height:{30 + (k * 37) % 60}%;animation-delay:-{(k * .37) % 3.2:.2f}s"></i>' for k in range(30))
    nums = "".join(f'<span class="num" style="left:{rnd.randint(4, 92)}%;top:{rnd.randint(8, 60)}%;animation-delay:-{rnd.uniform(0, 8):.1f}s">{v}</span>'
                   for v in ["38", "13 th", "50 j", "$50K", "72%", "0,83", "Menikah", "40 j", "≤50K"])
    tabular = f'<div class="eq">{bars}</div>{nums}'
    # Suara: gelombang suara memancar + label suara yang muncul
    rings = "".join(f'<span class="ring" style="animation-delay:-{k * 1.1:.1f}s"></span>' for k in range(6))
    tags = "".join(f'<span class="stag" style="left:{x}%;top:{y}%;animation-delay:-{d}s">{t}</span>'
                   for t, x, y, d in [("Anjing", 8, 18, 0), ("Hujan", 74, 12, 2.5), ("Sirene", 82, 58, 5), ("Bayi menangis", 6, 66, 1.5),
                                      ("Ketukan pintu", 58, 78, 4), ("Ayam jago", 30, 8, 6.5), ("Lonceng", 40, 84, 3)])
    wave = ('<svg class="dsvg" viewBox="0 0 1100 700" preserveAspectRatio="none"><path class="sw" d="M0 350 Q 69 250 137 350 T 275 350 T 412 350 T 550 350 T 687 350 T 825 350 T 962 350 T 1100 350"/>'
            '<path class="sw s2" d="M0 350 Q 69 430 137 350 T 275 350 T 412 350 T 550 350 T 687 350 T 825 350 T 962 350 T 1100 350"/></svg>')
    suara = ('<style>.ring{position:absolute;left:50%;top:50%;width:160px;height:160px;margin:-80px 0 0 -80px;border-radius:50%;border:2px solid rgba(180,167,245,.5);'
             'opacity:0;animation:ringp 6.6s ease-out infinite}@keyframes ringp{0%{transform:scale(.3);opacity:.9}100%{transform:scale(5.5);opacity:0}}'
             '.stag{position:absolute;padding:6px 12px;border-radius:999px;border:1px solid rgba(255,255,255,.18);background:rgba(255,255,255,.05);color:#D8D2F7;font-size:13px;'
             'opacity:0;animation:stag 8s ease-in-out infinite}@keyframes stag{0%,100%{opacity:0;transform:translateY(10px)}20%,60%{opacity:.85;transform:none}}'
             '.sw{fill:none;stroke:rgba(180,167,245,.35);stroke-width:2;stroke-dasharray:14 10;animation:swm 3s linear infinite}.s2{stroke:rgba(246,193,119,.3);animation-duration:4.5s}'
             '@keyframes swm{to{stroke-dashoffset:-240}}@media (prefers-reduced-motion:reduce){.ring,.stag,.sw{animation:none}.stag{opacity:.6}}</style>'
             f'{wave}{rings}{tags}')
    # Evaluasi: kotak heatmap berdenyut + garis kurva training
    tiles = "".join(f'<i style="animation-delay:-{(k * .61) % 4:.2f}s"></i>' for k in range(12 * 7))
    evaluasi = (f'<div class="hm">{tiles}</div><svg class="dsvg" viewBox="0 0 1100 700" preserveAspectRatio="none">'
                '<path class="curve" d="M0 600 C 150 380 300 300 450 250 S 750 190 1100 170"/>'
                '<path class="curve c2" d="M0 640 C 150 460 300 380 450 330 S 750 280 1100 260"/></svg>')
    return [gambar, teks, tabular, suara, evaluasi]


def page_home():
    chrome("home", "home")
    picked = _etalase(items=showcase_items(), key="etalase", default=None)
    if picked and picked.get("t") != st.session_state.get("etalase_t"):
        st.session_state.etalase_t = picked["t"]
        st.switch_page(PAGES[picked["open"]])
    html(P.hero("Tentang dashboard ini", "Empat model, satu dashboard",
                "Model dari Modul 5 (gambar, teks, tabular) ditambah satu model baru: tebak suara lingkungan. Pilih model di etalase atas, "
                "atau coba model teks langsung di bawah."))
    total = sum(n_test(t) for t in ["image", "text", "tabular", "sound"])
    stats = [("4", "model siap dicoba"), (P.idn(total, 0), "data test dinilai"),
             (P.count(meta("sound")["test_accuracy"] * 100), "akurasi model tambahan"), ("2", "cara deploy: Streamlit dan Flask")]
    html('<div style="display:flex;flex-wrap:wrap;gap:14px 0">' + "".join(
        f'<div style="display:flex;flex-direction:column;gap:4px;padding:4px 20px;border-left:1px solid rgba(255,255,255,0.12)">'
        f'<span class="m6-big" style="font-size:34px">{v}</span><span class="m6-k">{l}</span></div>' for v, l in stats) + "</div>")
    quick_try()

    with st.container(key="pipe"):
        steps = [("Latih di Colab", "Model Modul 5 dilatih ulang, ditambah model suara.", P.idn(sum(n_test(t) for t in ['image', 'text', 'tabular', 'sound']), 0), "data test dinilai"),
                 ("Simpan model", "Disimpan ke format yang ringan dimuat.", "4", "file model disimpan"),
                 ("Muat sekali", "Model dimuat satu kali lalu disimpan di cache.", "4", "model di cache"),
                 ("Prediksi langsung", "Input diproses persis seperti saat pelatihan.", "4", "halaman prediksi")]
        stations = "".join(f'<div style="display:flex;flex-direction:column;align-items:center;text-align:center;gap:8px;padding:14px;border-radius:16px;'
                           f'border:1px solid rgba(255,255,255,.1);background:rgba(16,20,24,.7)"><span class="m6-snum" style="animation:m6-hit 4.6s linear {k * 1.15:.2f}s infinite">{k + 1}</span>'
                           f'<span style="font-weight:600;font-size:15px">{t}</span><span class="m6-k" style="line-height:1.45">{d}</span>'
                           f'<span><span class="m6-big" style="font-size:24px;color:#F6C177">{v}</span> <span class="m6-k">{u}</span></span></div>'
                           for k, (t, d, v, u) in enumerate(steps))
        packets = "".join(f'<span class="m6-pkt" style="animation-delay:-{i * 0.77:.2f}s"></span>' for i in range(6))
        html(f'''<div style="display:flex;flex-direction:column;gap:6px;margin-bottom:12px"><span style="font-family:'Inter Tight',sans-serif;font-size:20px">Dari notebook ke web</span>
<span class="m6-k">Paket data mengalir dari notebook sampai hasil prediksi. Pilih langkah di bawah untuk melihat kodenya.</span></div>
<div style="position:relative"><div class="m6-hide-sm" aria-hidden="true" style="position:absolute;left:12.5%;right:12.5%;top:29px;height:2px;background:rgba(246,193,119,.22)">{packets}</div>
<div class="m6-grid" style="--cols:4;--cols-sm:2;position:relative;gap:10px">{stations}</div></div>''')
        codes = [("model.fit(train_ds, validation_data=val_ds,\n          epochs=EPOCHS, callbacks=[early_stop])",
                  "Akurasi test: " + ", ".join(f"{P.idn(meta(t)['test_accuracy'] * 100)}% ({n})" for t, n in
                                               [("image", "gambar"), ("text", "teks"), ("tabular", "tabular"), ("sound", "suara")]) + "."),
                 ('model.save("mobilenetv2_rps.keras")\nquantize_dynamic("roberta.onnx", "roberta_sentiment_int8.onnx",\n                 weight_type=QuantType.QInt8)',
                  "RoBERTa diubah ke ONNX int8 supaya muat dan cepat di Streamlit Community Cloud."),
                 ('@st.cache_resource\ndef warm(name):\n    return {"image": inf.image_model, "text": inf.text_session, ...}[name]()',
                  "Model dimuat sekali saat pertama dipakai, lalu dipakai ulang oleh semua pengunjung."),
                 ("probs = inf.predict_image(gambar)   # resize 224, normalisasi sama seperti training\nlabel = max(probs, key=probs.get)",
                  "Hasil dan peluang tiap kelas langsung tampil di halaman model.")]
        tabs = st.tabs([f"{k + 1} · {s[0]}" for k, s in enumerate(steps)])
        for tab, (code, note) in zip(tabs, codes):
            with tab:
                st.code(code, language="python")
                st.caption(note)

    html('''<div style="display:flex;flex-direction:column;gap:14px"><span style="font-family:'Inter Tight',sans-serif;font-size:20px">Dua cara deploy</span>
<div class="m6-grid" style="--cols:2">
<div class="m6-card" style="display:flex;flex-direction:column;gap:8px"><span style="display:flex;align-items:center;gap:8px"><b>Streamlit</b>
<span class="m6-chip m6-live"><span class="m6-dot"></span>halaman ini</span></span><span class="m6-k" style="line-height:1.5">Keempat model dalam satu dashboard,
di-deploy di Streamlit Community Cloud.</span></div>
<div class="m6-card" style="display:flex;flex-direction:column;gap:8px"><span style="display:flex;align-items:center;gap:8px"><b>Flask</b>
<span class="m6-chip m6-live"><span class="m6-dot"></span>localhost:5001</span></span><span class="m6-k" style="line-height:1.5">Model tambahan (tebak suara)
sebagai web Flask dengan endpoint <code style="color:#F6C177">POST /predict</code>. Jalankan: <code style="color:#F6C177">PORT=5001 pdm run python flask_app/app.py</code></span></div>
</div></div>''')


# ================================================================ gambar
def page_image():
    chrome("gambar", "image")
    m = meta("image")
    html(P.hero("Task 1 / Klasifikasi gambar", "Batu, gunting, atau kertas?",
                "Pilih contoh atau unggah foto tangan berlatar putih polos. Garis pindai menandakan model sedang membaca gambar."))
    card = st.empty()
    t_try, t_how, t_perf = st.tabs(["Coba", "Cara kerja", "Performa"])
    with t_try:
        src = st.segmented_control("Sumber gambar", ["Contoh", "Unggah", "Kamera"], default="Contoh", label_visibility="collapsed")
        left, right = st.columns([1.1, 1], gap="large")
        img, truth, uri = None, None, None
        with left:
            if src == "Unggah":
                f = st.file_uploader("Unggah foto tangan", type=["png", "jpg", "jpeg", "webp"])
                img = Image.open(f).convert("RGB") if f else None
            elif src == "Kamera":
                f = st.camera_input("Foto gestur tanganmu")
                img = Image.open(f).convert("RGB") if f else None
            else:
                pick = st.session_state.setdefault("img_pick", 2)
                img, truth, uri = Image.open(SAMPLES[pick]).convert("RGB"), IMG_NAMES[SAMPLES[pick].stem.split("_")[0]], img_uri(pick)
            if img is not None:
                if uri is None:
                    import io, base64
                    buf = io.BytesIO()
                    img.copy().resize((480, int(480 * img.height / img.width))).save(buf, "JPEG", quality=85)
                    uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
                corners = "".join(f'<span class="m6-corner" style="{pos}"></span>' for pos in [
                    "left:14px;top:14px;border-left-width:2px;border-top-width:2px", "right:14px;top:14px;border-right-width:2px;border-top-width:2px",
                    "left:14px;bottom:14px;border-left-width:2px;border-bottom-width:2px", "right:14px;bottom:14px;border-right-width:2px;border-bottom-width:2px"])
                html(f'<div style="position:relative;border-radius:16px;overflow:hidden;aspect-ratio:4/3;background:#fff">'
                     f'<img src="{uri}" alt="Gambar yang ditebak" style="width:100%;height:100%;object-fit:contain"><div class="m6-scan"></div>{corners}</div>')
            if src == "Contoh":
                html("""<style>[class*="st-key-tile_"] { position: relative; } [class*="st-key-tile_"] [data-testid="stElementContainer"]:has(.stButton) { position: absolute !important; inset: 0; z-index: 3; width: 100% !important; height: 100%; }
[class*="st-key-tile_"] .stButton { width: 100%; height: 100%; }
[class*="st-key-tile_"] .stButton button { position: absolute; inset: 0; width: 100%; height: 100%; min-height: 0; padding: 0; opacity: 0; cursor: pointer; }
[class*="st-key-tile_"]:hover img { border-color: rgba(246,193,119,.5); } [class*="st-key-tile_"] img { border-radius: 12px; border: 2px solid transparent; }
.st-key-tile_""" + str(st.session_state.img_pick) + """ img { border-color: #F6C177; }</style>""")
                tiles = st.columns(len(SAMPLES), gap="small")
                for i, t in enumerate(tiles):
                    with t, st.container(key=f"tile_{i}"):
                        html(f'<img src="{img_uri(i, 96)}" alt="" style="width:100%;aspect-ratio:1;object-fit:cover;display:block">')
                        if st.button(f"Pilih contoh {i + 1}", key=f"tilebtn_{i}"):
                            st.session_state.img_pick = i
                            st.rerun()
        with right:
            if img is None:
                st.info("Unggah foto atau ambil foto dengan kamera untuk ditebak.")
            else:
                warm("image")
                probs = timed("image", inf.predict_image, img)
                label = max(probs, key=probs.get)
                name = IMG_NAMES.get(label, label)
                verdict = ""
                if truth:
                    good = name == truth
                    c = OK if good else BAD
                    verdict = (f'<span class="m6-chip" style="align-self:flex-start;background:{c}22;color:{c};font-weight:600">'
                               f'{"Benar" if good else "Salah"}, label asli {truth}</span>')
                order = ["Batu", "Gunting", "Kertas"]
                pn = {IMG_NAMES[k]: v for k, v in probs.items()}
                bars = "".join(P.bar(n, pn[n] * 100, OK if n == name else SOFT, bold=n == name) for n in order)
                html(f'''<div class="m6-card m6-res" style="position:relative;display:flex;flex-direction:column;gap:18px;min-height:420px">
<div class="m6-skel" aria-hidden="true"><span class="m6-orb"></span>Model sedang membaca gambar…</div>
<span class="m6-k">Tebakan model</span><div style="font-family:'Inter Tight',sans-serif;font-size:52px;line-height:1">{P.scramble(name)}</div>
{verdict}{bars}<span class="m6-k" style="margin-top:auto;line-height:1.5">Model dilatih dengan foto tangan berlatar putih polos.
Foto dengan latar ramai bisa membuat tebakan meleset.</span></div>''')
    with t_how:
        how_it_works([("Foto", "Diubah ke 224×224 piksel RGB, sama seperti saat training"),
                      ("MobileNetV2", "Bobot ImageNet mengekstrak ciri bentuk tangan"),
                      ("3 kelas", "Lapisan akhir memilih batu, gunting, atau kertas")])
    with t_perf:
        performance("image", [("Akurasi test", P.idn(m["test_accuracy"] * 100) + "%"), ("Data test", f"{n_test('image')} gambar"),
                              ("Salah tebak", str(n_test("image") - int(np.trace(np.array(m["confusion_matrix"])))))], IMG_NAMES)
    id_card(card, "image", "MobileNetV2", "Klasifikasi gambar · Task 1", ["computer vision", "transfer learning ImageNet", ".keras"],
            m["test_accuracy"], "semua data test benar" if m["test_accuracy"] == 1 else None)


# ================================================================ teks
def word_importance(text: str, target: int) -> list[tuple[str, float]]:
    """Leave-one-out: seberapa besar peluang kelas tebakan turun kalau satu kata dihapus."""
    words = inf.clean_text(text).split()[:40]
    variants = [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
    Pm = inf.predict_texts([" ".join(words)] + variants)
    base = Pm[0, target]
    return [(w, float(base - Pm[i + 1, target])) for i, w in enumerate(words)]


def page_text():
    chrome("teks", "text")
    m = meta("text")
    html(P.hero("Task 2 / Klasifikasi teks", "Ulasan ini positif, netral, atau negatif?",
                "Ketik ulasan berbahasa Inggris. Kata yang paling mendorong tebakan akan diberi warna."))
    gain = (m["test_accuracy"] - m["accuracy_before_finetune"]) * 100
    card = st.empty()
    t_try, t_csv, t_how, t_perf = st.tabs(["Coba", "Banyak ulasan (CSV)", "Cara kerja", "Performa"])
    with t_try:
        examples = {"Kecewa": "the keyboard stopped working after two days and the keys feel cheap, disappointed",
                    "Puas": "this mouse works perfectly and the battery lasts long",
                    "Datar": "it is a laptop stand, it holds the laptop",
                    "Campur": "great sound for the price but the cable feels cheap"}
        pick = st.pills("Contoh ulasan", list(examples), default="Kecewa", label_visibility="collapsed")
        if st.session_state.get("txt_src") != pick:
            st.session_state.txt_src = pick
            if pick:
                st.session_state.txt = examples[pick]
        left, right = st.columns([1.15, 1], gap="large")
        with left:
            text = st.text_area("Ulasan (bahasa Inggris)", key="txt", height=110)
        if not text.strip():
            right.info("Tulis ulasan untuk ditebak.")
        else:
            warm("text")
            probs = timed("text", inf.predict_text, text)
            label = max(probs, key=probs.get)
            target = m["labels"].index(label)
            imp = word_importance(text, target)
            top = max([abs(v) for _, v in imp] + [1e-6])
            good = {"negative": "242,139,130", "positive": "127,211,168", "neutral": "195,201,207"}[label]
            spans = []
            for w, v in imp:
                a = min(abs(v) / top, 1.0) * 0.55
                bg = f"rgba({good},{a:.2f})" if v > 0 else f"rgba(138,180,248,{a:.2f})"
                spans.append(f'<span title="{v * 100:+.1f}%" style="background:{bg};border-radius:6px;padding:1px 4px">{P.esc(w)}</span>')
            with left:
                html(f'<div class="m6-card" style="font-size:17px;line-height:2">{" ".join(spans)}</div>')
                st.caption(f"Warna = kata yang mendorong ke **{SENT_NAMES[label]}**, biru = kata yang melawannya. "
                           "Tiap kata dihapus satu per satu lalu dilihat seberapa besar peluangnya berubah.")
                with st.expander("Token yang dibaca RoBERTa"):
                    html(" ".join(f'<span class="m6-tag" style="font-family:monospace;display:inline-block;margin:2px">{P.esc(t)}</span>'
                                  for t in inf.text_tokens(text)))
                    st.caption("Ġ = penanda spasi di depan kata (byte-level BPE). <s> dan </s> = token awal dan akhir.")
            pos = (probs["positive"] - probs["negative"] + 1) / 2 * 100
            col = SENT_COLORS[label]
            bars = "".join(P.bar(SENT_NAMES[k], probs[k] * 100, SENT_COLORS[k], bold=k == label) for k in ["negative", "neutral", "positive"])
            with right:
                html(f'''<div class="m6-card m6-res" style="display:flex;flex-direction:column;gap:16px">
<div style="font-family:'Inter Tight',sans-serif;font-size:44px;line-height:1;color:{col}">{P.scramble(SENT_NAMES[label])}</div>
<span class="m6-k">Posisi sentimen</span>
<div style="position:relative;height:14px;border-radius:99px;background:linear-gradient(90deg,#F28B82,#9AA3AD 50%,#7FD3A8)">
<span style="position:absolute;left:{pos:.1f}%;top:-7px;width:4px;height:28px;margin-left:-2px;border-radius:4px;background:#fff;box-shadow:0 0 12px #fff;
animation:m6-slide 1s cubic-bezier(.2,.7,.2,1) .85s both"></span></div>
<div class="m6-k" style="display:flex;justify-content:space-between"><span>Negatif</span><span>Netral</span><span>Positif</span></div>{bars}</div>
<style>@keyframes m6-slide {{ from {{ left: 50%; }} }}</style>''')
    with t_csv:
        f = st.file_uploader("Unggah CSV berisi kolom teks ulasan", type=["csv"])
        if f:
            df = pd.read_csv(f)
            col = st.selectbox("Kolom teks", df.columns)
            if st.button("Analisis semua ulasan", type="primary"):
                warm("text")
                texts = df[col].fillna("").astype(str).tolist()[:500]
                bar = st.progress(0.0, text="Menganalisis…")
                Ps = []
                for i in range(0, len(texts), 32):
                    Ps.append(inf.predict_texts(texts[i:i + 32]))
                    bar.progress(min(1.0, (i + 32) / len(texts)), text=f"Menganalisis {min(i + 32, len(texts))}/{len(texts)} ulasan")
                Pm = np.concatenate(Ps)
                out = df.head(len(texts)).copy()
                out["prediksi"] = [SENT_NAMES[m["labels"][i]] for i in Pm.argmax(1)]
                out["keyakinan"] = Pm.max(1).round(3)
                counts = out["prediksi"].value_counts()
                fig = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=0.6,
                                       marker=dict(colors=[{"Positif": OK, "Netral": SOFT, "Negatif": BAD}[k] for k in counts.index])))
                chart_layout(fig, 300, title="Komposisi sentimen")
                st.dataframe(out, width="stretch")
                st.download_button("Unduh hasil (CSV)", out.to_csv(index=False), "hasil_sentimen.csv", "text/csv")
    with t_how:
        how_it_works([("Ulasan", "Dibersihkan lalu dipecah jadi token, maksimal 128"),
                      ("RoBERTa", "Membaca konteks seluruh kalimat (ONNX int8)"),
                      ("3 kelas", "Negatif, netral, atau positif")])
    with t_perf:
        performance("text", [("Akurasi test", P.idn(m["test_accuracy"] * 100) + "%"), ("Macro F1", P.idn(m["macro_f1"], 3)),
                             ("Sebelum fine-tune", P.idn(m["accuracy_before_finetune"] * 100) + "%")], SENT_NAMES)
    id_card(card, "text", "RoBERTa-base", "Klasifikasi sentimen · Task 2", ["NLP", "fine-tuned", "ONNX int8"], m["test_accuracy"],
            f"+{P.idn(gain)} poin vs sebelum fine-tune")


# ================================================================ tabular
TAB_LABELS = {"age": "Umur", "workclass": "Jenis pekerjaan", "fnlwgt": "Bobot sensus (fnlwgt)", "educational-num": "Lama pendidikan",
              "marital-status": "Status pernikahan", "occupation": "Pekerjaan", "relationship": "Hubungan keluarga", "race": "Ras",
              "gender": "Jenis kelamin", "capital-gain": "Capital gain ($)", "capital-loss": "Capital loss ($)",
              "hours-per-week": "Jam kerja per minggu", "native-country": "Negara asal"}


def gauge(prob: float, prev: float) -> str:
    import math
    ticks = "".join(f'<line x1="{130 + 92 * math.cos(math.pi * (1 - t / 10)):.1f}" y1="{135 - 92 * math.sin(math.pi * (1 - t / 10)):.1f}" '
                    f'x2="{130 + 84 * math.cos(math.pi * (1 - t / 10)):.1f}" y2="{135 - 84 * math.sin(math.pi * (1 - t / 10)):.1f}" '
                    'stroke="rgba(255,255,255,0.3)" stroke-width="1.5"/>' for t in range(11))
    deg, pdeg = -90 + prob * 180, -90 + prev * 180
    col = OK if prob > 0.5 else WARM
    arc = ('<path d="M20 135 A110 110 0 0 1 240 135" fill="none" stroke="rgba(255,255,255,0.1)" stroke-width="16" stroke-linecap="round"/>'
           f'<path class="a" d="M20 135 A110 110 0 0 1 240 135" fill="none" stroke="{col}" stroke-width="16" stroke-linecap="round" pathLength="100"/>'
           + ticks)
    arc_css = (f".a{{stroke-dasharray:{prob * 100:.1f} 100;animation:arc 1.2s cubic-bezier(.2,.7,.2,1) both}}"
               f"@keyframes arc{{from{{stroke-dasharray:{prev * 100:.1f} 100}}}}")
    return f'''<style>@keyframes m6-needle {{ from {{ transform: rotate({pdeg:.1f}deg); }} }}</style>
<div style="position:relative;width:260px;height:150px;margin:0 auto">{P.svg_img(arc, 260, 150, css=arc_css)}
<span style="position:absolute;left:50%;bottom:16px;width:3px;height:100px;margin-left:-1.5px;border-radius:3px;background:#E9ECEF;transform-origin:50% 100%;
transform:rotate({deg:.1f}deg);animation:m6-needle 1.2s cubic-bezier(.2,.9,.3,1.2) both;box-shadow:0 0 12px rgba(233,236,239,.5)"></span>
<span style="position:absolute;left:50%;bottom:8px;width:16px;height:16px;margin-left:-8px;border-radius:50%;background:#E9ECEF"></span></div>
<div style="text-align:center"><div class="m6-big" style="font-size:48px;line-height:1">{P.idn(prob * 100, 0)}%</div>
<div class="m6-k">peluang pendapatan di atas $50K per tahun</div></div>'''


def page_tabular():
    chrome("tabular", "tabular")
    m, p = meta("tabular"), inf.tabular_prep()
    html(P.hero("Task 3 / Klasifikasi tabular", "Pendapatannya di atas $50K per tahun?",
                "Geser data orang di kiri, peluangnya berubah langsung. Batang di latar bergerak seperti data yang terus mengalir."))
    card = st.empty()
    t_try, t_how, t_perf = st.tabs(["Coba", "Cara kerja", "Performa"])
    examples = m.get("examples", [])
    with t_try:
        if "tab_row" not in st.session_state:
            st.session_state.tab_row = dict(examples[0]) if examples else {}
        row = st.session_state.tab_row
        left, right = st.columns([1.1, 1], gap="large")
        vals = {}
        with left:
            c1, c2 = st.columns([1, 1.4], vertical_alignment="center")
            if c1.button("Isi contoh data asli", width="stretch"):
                st.session_state.tab_row = dict(random.choice(examples))
                for f in p["features"]:
                    st.session_state.pop(f"in_{f}", None)
                st.rerun()
            if row.get(p["target"]) is not None:
                c2.caption(f"Label sebenarnya contoh ini: **{'> $50K' if int(row[p['target']]) == 1 else '≤ $50K'}**")
            for f in ["age", "educational-num", "hours-per-week"]:
                lo, hi, med = (int(x) for x in p["num_ranges"][f])
                cur = int(row.get(f, med) if row.get(f) is not None else med)
                vals[f] = st.slider(TAB_LABELS[f], lo, hi, cur, key=f"in_{f}")
            opts = p["encoders"]["marital-status"]
            cur = row.get("marital-status") if row.get("marital-status") in opts else opts[0]
            vals["marital-status"] = st.selectbox(TAB_LABELS["marital-status"], opts, index=opts.index(cur), key="in_marital-status")
            with st.expander("Kolom lainnya"):
                g = st.columns(2)
                rest = [f for f in p["features"] if f not in vals]
                for i, f in enumerate(rest):
                    with g[i % 2]:
                        if f in p["cat_cols"]:
                            opts = p["encoders"][f]
                            cur = row.get(f) if row.get(f) in opts else opts[0]
                            vals[f] = st.selectbox(TAB_LABELS.get(f, f), opts, index=opts.index(cur), key=f"in_{f}")
                        else:
                            lo, hi, med = (int(x) for x in p["num_ranges"][f])
                            cur = int(row.get(f, med) if row.get(f) is not None else med)
                            vals[f] = st.number_input(TAB_LABELS.get(f, f), lo, hi, cur, step=1, key=f"in_{f}")
        with right:
            warm("tabular")
            prob = float(timed("tabular", inf.predict_tabular, [vals])[0])
            prev = st.session_state.get("tab_prev", 0.0)
            st.session_state.tab_prev = prob
            imp = pd.Series(m["importance"]).clip(lower=0).sort_values(ascending=False).head(6)
            mx = imp.max()
            rows = ""
            for f, v in imp.items():
                r = v / mx
                lvl, c = ("Tinggi", WARM) if r > 0.7 else (("Sedang", SOFT) if r > 0.3 else ("Rendah", MUTED))
                rows += (f'<div style="display:grid;grid-template-columns:minmax(0,1fr) 64px 90px;gap:10px;align-items:center;font-size:13px">'
                         f'<span>{TAB_LABELS.get(f, f)}</span><span style="font-size:11px;color:{c};border:1px solid {c}55;border-radius:99px;'
                         f'text-align:center;padding:2px 0">{lvl}</span><div class="m6-track" style="height:6px"><div class="m6-fill" style="width:{r * 100:.0f}%;background:{c}"></div></div></div>')
            html(f'<div class="m6-card" style="display:flex;flex-direction:column;gap:16px">{gauge(prob, prev)}'
                 f'<div style="display:flex;flex-direction:column;gap:10px"><span class="m6-k">Faktor paling berpengaruh (permutation importance, data test)</span>{rows}</div></div>')
        num_opts = [f for f in p["num_cols"] if f != "fnlwgt"]
        f = st.selectbox("Simulasi what-if: ubah satu kolom, lihat peluangnya", num_opts, format_func=lambda x: TAB_LABELS.get(x, x),
                         index=num_opts.index("educational-num"))
        lo, hi, _ = p["num_ranges"][f]
        xs = np.linspace(lo, min(hi, 100000 if "capital" in f else hi), 30)
        probs = inf.predict_tabular([{**vals, f: x} for x in xs])
        fig = go.Figure(go.Scatter(x=xs, y=probs * 100, mode="lines", line=dict(color=WARM, width=3), fill="tozeroy",
                                   fillcolor="rgba(246,193,119,0.08)", hovertemplate="%{x:.0f} → %{y:.1f}%<extra></extra>"))
        fig.add_hline(y=50, line_dash="dot", line_color=MUTED)
        fig.add_vline(x=vals[f], line_color=INK)
        chart_layout(fig, 260, yaxis_title="Peluang > $50K (%)", xaxis_title=TAB_LABELS.get(f, f), showlegend=False)
    with t_how:
        how_it_works([("13 kolom", "Angka dinormalisasi (log1p + scaler), kategori diubah jadi embedding"),
                      ("Transformer", "Attention mencari hubungan antar kolom"),
                      ("Peluang", "Di atas atau di bawah $50K per tahun")])
    with t_perf:
        performance("tabular", [("Akurasi test", P.idn(m["test_accuracy"] * 100) + "%"), ("Macro F1", P.idn(m["macro_f1"], 3)),
                                ("Data test", f"{P.idn(n_test('tabular'), 0)} orang")], {"<=50K": "≤ $50K", ">50K": "> $50K"})
    id_card(card, "tabular", "FT-Transformer", "Klasifikasi tabular · Task 3", ["tabular", "transformer", "dilatih dari nol"], m["test_accuracy"])


# ================================================================ extra: suara lingkungan
SOUND_SAMPLES = sorted((inf.MODEL_DIR / "sound" / "samples").glob("*.wav"))


def sound_label(path) -> str:
    m = meta("sound")
    return m["labels_id"][m["classes"].index(path.stem)]


@st.cache_data(show_spinner=False)
def sound_from_bytes(data: bytes) -> np.ndarray:
    return inf.load_audio(data)


def page_sound():
    chrome("suara", "sound")
    m = meta("sound")
    cnn_acc = m["cnn"]["accuracy"]
    html(P.hero("Model tambahan / ESC-50", "Suara apa ini?",
                "Dengarkan contoh, rekam lewat mikrofon, atau unggah file suara. Model mengenali 50 jenis suara lingkungan, "
                "dari gonggongan anjing sampai sirene.", rec=True))
    card = st.empty()
    t_try, t_how, t_perf = st.tabs(["Coba", "Cara kerja", "Performa"])
    with t_try:
        src = st.segmented_control("Sumber suara", ["Contoh", "Rekam", "Unggah"], default="Contoh", label_visibility="collapsed")
        wave, truth = None, None
        if src == "Rekam":
            rec = st.audio_input("Rekam suara di sekitarmu (sekitar 5 detik)")
            if rec:
                wave = sound_from_bytes(rec.getvalue())
        elif src == "Unggah":
            f = st.file_uploader("Unggah file suara", type=["wav", "mp3", "ogg", "flac"])
            if f:
                wave = sound_from_bytes(f.getvalue())
        else:
            order = ["dog", "rooster", "cat", "rain", "thunderstorm", "crying_baby", "coughing", "siren", "church_bells",
                     "clock_alarm", "car_horn", "door_wood_knock"]
            paths = sorted(SOUND_SAMPLES, key=lambda p: order.index(p.stem) if p.stem in order else 99)
            names = [sound_label(p) for p in paths]
            pick = st.pills("Contoh suara dari data test", names, default=names[0], key="sound_pick") or names[0]
            path = paths[names.index(pick)]
            wave, truth = sound_from_bytes(path.read_bytes()), pick
        if wave is None:
            st.info("Pilih contoh, rekam, atau unggah suara untuk ditebak.")
        elif float(np.abs(wave).max()) < 1e-4:
            st.warning("Suaranya hening. Coba rekam lebih dekat ke sumber suara.")
        else:
            warm("sound")
            probs, spec = timed("sound", inf.predict_sound, wave)
            top = sorted(probs.items(), key=lambda kv: -kv[1])
            name = top[0][0]
            left, right = st.columns([1.1, 1], gap="large")
            with left:
                st.audio(inf.wav_bytes(wave), format="audio/wav")
                fig = go.Figure(go.Heatmap(z=spec.T, colorscale=[[0, "#0B0E11"], [0.55, "#7A4E2A"], [1, "#F6C177"]], showscale=False,
                                           hovertemplate="frame %{x} · mel %{y}<extra></extra>"))
                fig.update_xaxes(title="waktu (frame 10 ms)", showgrid=False)
                fig.update_yaxes(title="frekuensi (mel)", showgrid=False)
                chart_layout(fig, 250, title=f"Log-mel spectrogram · {len(wave) / inf.SR:.1f} detik", margin=dict(l=8, r=8, t=36, b=8))
            with right:
                verdict = ""
                if truth:
                    good = name == truth
                    c = OK if good else BAD
                    verdict = (f'<span class="m6-chip" style="align-self:flex-start;background:{c}22;color:{c};font-weight:600">'
                               f'{"Benar" if good else "Salah"}, label asli {truth}</span>')
                bars = "".join(P.bar(n, v * 100, OK if i == 0 else SOFT, bold=i == 0) for i, (n, v) in enumerate(top[:5]))
                html(f'''<div class="m6-card m6-res" style="position:relative;display:flex;flex-direction:column;gap:16px;min-height:380px">
<div class="m6-skel" aria-hidden="true"><span class="m6-orb"></span>Model sedang mendengarkan…</div>
<span class="m6-k">Tebakan model · kelompok {P.esc(inf.sound_group(name))}</span>
<div style="font-family:'Inter Tight',sans-serif;font-size:46px;line-height:1">{P.scramble(name)}</div>{verdict}{bars}</div>''')
            cnn_probs = inf.predict_sound_cnn(wave)

            def side(title, acc, pr, good):
                t2 = sorted(pr.items(), key=lambda kv: -kv[1])[:3]
                border = "rgba(127,211,168,0.4)" if good else "rgba(255,255,255,0.12)"
                return (f'<div style="display:flex;flex-direction:column;gap:10px;padding:16px;border-radius:16px;border:1px solid {border}">'
                        f'<div style="display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap"><b>{title}</b><span class="m6-k">akurasi test {P.idn(acc * 100)}%</span></div>'
                        + "".join(P.bar(n, v * 100, OK if i == 0 and good else (SOFT if i == 0 else BAD), bold=i == 0) for i, (n, v) in enumerate(t2)) + "</div>")
            cnn_top = max(cnn_probs, key=cnn_probs.get)
            html(f'''<div class="m6-card" style="display:flex;flex-direction:column;gap:14px"><span style="font-family:'Inter Tight',sans-serif;font-size:20px">
Suara yang sama, dua model</span><div class="m6-grid" style="--cols:2">{side("YAMNet + classifier", m["test_accuracy"], probs, True)}
{side("CNN dari nol", cnn_acc, cnn_probs, cnn_top == name)}</div><span class="m6-k" style="line-height:1.5">YAMNet sudah belajar dari ±2 juta klip
AudioSet sebelum dilatih ulang dengan ESC-50, sedangkan CNN hanya belajar dari 1.200 rekaman train. Itu sebabnya YAMNet jauh lebih akurat.</span></div>''')
        html('''<div class="m6-card" style="display:flex;gap:20px;flex-wrap:wrap;align-items:center">
<div style="flex:1 1 280px;display:flex;flex-direction:column;gap:10px"><span style="display:flex;align-items:center;gap:8px">
<span style="font-family:'Inter Tight',sans-serif;font-size:20px">Versi Flask</span><span class="m6-chip m6-live"><span class="m6-dot"></span>deploy kedua</span></span>
<span style="color:#C3C9CF;line-height:1.55;font-size:14px">Model suara yang sama juga berjalan sebagai web Flask terpisah. Rekaman atau file dikirim ke
<code style="color:#F6C177">POST /predict</code>, hasilnya kembali dalam format JSON.</span>
<pre class="m6-code"><code>PORT=5001 pdm run python flask_app/app.py
# buka http://localhost:5001</code></pre></div>
<div style="flex:1 1 260px;border-radius:14px;overflow:hidden;border:1px solid rgba(255,255,255,0.14);background:#0B0E11">
<div style="display:flex;align-items:center;gap:6px;padding:8px 10px;border-bottom:1px solid rgba(255,255,255,0.08)">
<span style="width:8px;height:8px;border-radius:50%;background:#F28B82"></span><span style="width:8px;height:8px;border-radius:50%;background:#F6C177"></span>
<span style="width:8px;height:8px;border-radius:50%;background:#7FD3A8"></span><span style="margin-left:8px;font-size:11px;color:#9AA3AD;border-radius:6px;padding:2px 8px;
background:rgba(255,255,255,0.05)">localhost:5001/predict</span></div><div style="display:flex;gap:10px;padding:12px;align-items:center">
<div style="flex:0 0 90px;height:90px;border-radius:8px;background:#151A1F;display:flex;align-items:center;justify-content:center;gap:3px">'''
             + "".join(f'<i class="m6-eqbar" style="height:{18 + (k * 29) % 56}px;animation-delay:-{k * .13:.2f}s"></i>' for k in range(9)) + '''</div>
<div style="flex:1;display:flex;flex-direction:column;gap:6px;font-size:12px"><span style="color:#9AA3AD">respons JSON</span>
<code style="color:#7FD3A8;font-size:12px;line-height:1.5">{"top": [{"label": "Sirene", ...}],<br>&nbsp;"cnn": [...], "ms": 41.2}</code></div></div></div></div>''')
    with t_how:
        how_it_works([("Suara", "Diubah ke 16 kHz mono, lalu dipotong per 0,96 detik"),
                      ("YAMNet", "Model AudioSet mengubah tiap potongan jadi 1.024 angka ciri suara"),
                      ("Classifier", "Rata-rata ciri masuk Dense 256 → 50 kelas ESC-50")])
        html('''<div class="m6-card" style="display:flex;flex-direction:column;gap:8px"><span class="m6-k">Kenapa dua model?</span>
<span style="line-height:1.6;color:#C3C9CF">CNN dari nol melihat log-mel spectrogram 5 detik (498 × 64) sebagai gambar dan hanya belajar dari 1.200 rekaman.
YAMNet sudah dilatih pada ±2 juta klip YouTube (AudioSet), jadi cukup ditambah classifier kecil. Keduanya diuji pada fold 5 ESC-50 yang sama.</span></div>''')
    with t_perf:
        performance("sound", [("Akurasi YAMNet", P.idn(m["test_accuracy"] * 100) + "%"), ("CNN dari nol", P.idn(cnn_acc * 100) + "%"),
                              ("Top-3 YAMNet", P.idn(m["yamnet"]["top3_accuracy"] * 100) + "%"), ("Data test", f"{n_test('sound')} rekaman")], top=16)
    id_card(card, "sound", "YAMNet + classifier", "Model tambahan · dataset baru (suara)", ["model tambahan", "ESC-50", "transfer learning AudioSet", "juga di Flask"],
            m["test_accuracy"], f"+{P.idn((m['test_accuracy'] - cnn_acc) * 100)} poin vs CNN dari nol")


# ================================================================ evaluasi
def page_eval():
    chrome("evaluasi", "eval")
    html(P.hero("Evaluasi", "Seberapa bagus tiap model, dan di mana salahnya?",
                "Perbandingan semua model, peta data suara, lalu detail tiap model: kurva training, confusion matrix, dan kesalahan yang paling sering."))
    rows = []
    for key, name in [("image", "Gambar / MobileNetV2"), ("text", "Teks / RoBERTa"), ("tabular", "Tabular / FT-Transformer"), ("sound", "Suara / YAMNet")]:
        mm = meta(key)
        rows.append({"Model": name, "Akurasi": mm["test_accuracy"], "Macro F1": mm["report"]["macro avg"]["f1-score"]})
    df = pd.DataFrame(rows)
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Akurasi", x=df["Model"], y=df["Akurasi"] * 100, marker_color=WARM,
                         text=[P.idn(v * 100) for v in df["Akurasi"]], textposition="outside"))
    fig.add_trace(go.Bar(name="Macro F1", x=df["Model"], y=df["Macro F1"] * 100, marker_color=COOL,
                         text=[P.idn(v * 100) for v in df["Macro F1"]], textposition="outside"))
    chart_layout(fig, 300, barmode="group", yaxis=dict(range=[0, 112], title="%"), legend=dict(orientation="h", y=1.15))

    emb = inf.load_json("sound", "embedding_2d.json")
    if emb:
        html('''<div style="display:flex;justify-content:space-between;align-items:baseline;gap:10px;flex-wrap:wrap;margin-top:6px">
<span style="font-family:'Inter Tight',sans-serif;font-size:20px">Peta data suara</span><span class="m6-k">''' + P.esc(emb["method"]) +
             ''' · 400 rekaman test (fold 5)</span></div>''')
        palette = ["#F6C177", "#8AB4F8", "#F28B82", "#7FD3A8", "#B4A7F5"]
        x, y, lab, pred = map(np.array, (emb["x"], emb["y"], emb["label"], emb["pred"]))
        names, groups = emb["labels_id"], emb["groups"]
        grp = lab // 10
        fig = go.Figure()
        for g, gname in enumerate(groups):
            s_ = grp == g
            fig.add_trace(go.Scattergl(x=x[s_], y=y[s_], mode="markers", name=gname,
                                       marker=dict(size=7, color=palette[g], opacity=0.85, line=dict(width=0)),
                                       customdata=np.array([[names[a], names[b]] for a, b in zip(lab[s_], pred[s_])]),
                                       hovertemplate="asli: %{customdata[0]}<br>tebakan: %{customdata[1]}<extra></extra>"))
        wrong = lab != pred
        fig.add_trace(go.Scattergl(x=x[wrong], y=y[wrong], mode="markers", name="salah tebak",
                                   marker=dict(size=12, color="rgba(0,0,0,0)", line=dict(width=1.5, color="#FFFFFF")), hoverinfo="skip"))
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        chart_layout(fig, 460, legend=dict(orientation="h", y=-0.05), margin=dict(l=0, r=0, t=10, b=10))
        st.caption("Tiap titik satu rekaman dari data test, warnanya menunjukkan kelompok suara. Rekaman yang mirip menurut YAMNet letaknya berdekatan. "
                   "Lingkaran putih = rekaman yang salah ditebak. Arahkan kursor untuk melihat label asli dan tebakannya.")

    choice = st.pills("Lihat detail model", ["Gambar", "Teks", "Tabular", "Tebak Suara"], default="Tebak Suara")
    key = {"Gambar": "image", "Teks": "text", "Tabular": "tabular", "Tebak Suara": "sound"}[choice or "Tebak Suara"]
    mm = meta(key)
    labels = {"image": [IMG_NAMES[c] for c in mm.get("class_names", [])], "text": [SENT_NAMES[l] for l in mm.get("labels", [])],
              "tabular": ["≤ $50K", "> $50K"], "sound": mm.get("labels_id", [])}[key]
    tiles = [("Akurasi test", P.idn(mm["test_accuracy"] * 100) + "%", None),
             ("Macro F1", P.idn(mm["report"]["macro avg"]["f1-score"], 3), None),
             ("Data test", P.idn(n_test(key), 0), None)]
    if key == "sound":
        tiles[0] = ("Akurasi test", tiles[0][1], f"+{P.idn((mm['test_accuracy'] - mm['cnn']['accuracy']) * 100)} poin vs CNN dari nol")
        tiles[2] = ("CNN dari nol", P.idn(mm["cnn"]["accuracy"] * 100) + "%", None)
    if key == "text":
        tiles[0] = ("Akurasi test", tiles[0][1], f"+{P.idn((mm['test_accuracy'] - mm['accuracy_before_finetune']) * 100)} poin vs sebelum fine-tune")
    html('<div class="m6-grid" style="--cols:3">' + "".join(
        f'<div class="m6-card"><div class="m6-k" style="display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap">{k}'
        + (f'<span class="m6-chip m6-delta">▲ {d}</span>' if d else "") + f'</div><div class="m6-big" style="font-size:34px">{v}</div></div>'
        for k, v, d in tiles) + "</div>")

    cm = np.array(mm["confusion_matrix"])
    c1, c2 = st.columns([1.4, 1], gap="large")
    with c1:
        big = len(cm) > 12
        fig = go.Figure(go.Heatmap(z=np.log1p(cm), x=labels, y=labels, showscale=False, text=cm, texttemplate="" if big else "%{text}",
                                   colorscale=[[0, "rgba(246,193,119,0.03)"], [0.5, "rgba(246,193,119,0.35)"], [1, "#F6C177"]],
                                   textfont=dict(size=11), hovertemplate="asli %{y} → tebakan %{x}: %{text}<extra></extra>"))
        if big:
            fig.update_xaxes(tickfont=dict(size=8), tickangle=-90)
            fig.update_yaxes(tickfont=dict(size=8))
        chart_layout(fig, 640 if big else 420, title="Confusion matrix (baris = label asli)", yaxis=dict(autorange="reversed"))
    with c2:
        pairs = sorted(((labels[i], labels[j], int(cm[i, j])) for i in range(len(cm)) for j in range(len(cm)) if i != j and cm[i, j] > 0),
                       key=lambda t: -t[2])[:6 if big else 4]
        items = "".join(f'<div style="display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid rgba(255,255,255,0.08);padding-bottom:10px">'
                        f'<span>{a} <span style="color:#9AA3AD">ditebak</span> {b}</span><span style="color:#F6C177;font-variant-numeric:tabular-nums">{n}×</span></div>'
                        for a, b, n in pairs) or '<span class="m6-k">Tidak ada salah tebak di data test.</span>'
        html(f'<div class="m6-card" style="display:flex;flex-direction:column;gap:14px"><span class="m6-k">Kesalahan paling sering</span>{items}</div>')
    h = mm["history"]
    fig = go.Figure()
    for k, color, dash in [("accuracy", COOL, None), ("val_accuracy", WARM, None), ("loss", COOL, "dot"), ("val_loss", WARM, "dot")]:
        if k in h:
            fig.add_trace(go.Scatter(y=h[k], x=list(range(1, len(h[k]) + 1)), name=k, line=dict(color=color, dash=dash, width=2.5)))
    chart_layout(fig, 320, title="Kurva training", xaxis_title="Epoch", legend=dict(orientation="h", y=-0.3))
    with st.expander("Laporan klasifikasi lengkap"):
        st.dataframe(pd.DataFrame(mm["report"]).T.drop(index=["accuracy"], errors="ignore").round(4), width="stretch")
    if key == "tabular" and "importance" in mm:
        imp = pd.Series(mm["importance"]).sort_values()
        fig = go.Figure(go.Bar(x=imp.values, y=[TAB_LABELS.get(i, i) for i in imp.index], orientation="h", marker_color=WARM))
        chart_layout(fig, 380, title="Kolom paling berpengaruh (permutation importance)")


# ================================================================ komponen & navigasi
_etalase = components.declare_component("etalase", path=str(inf.MODEL_DIR.parent / "components" / "etalase"))
_hotkeys = components.declare_component("hotkeys", path=str(inf.MODEL_DIR.parent / "components" / "hotkeys"))

PAGES = {
    "home": st.Page(page_home, title="Beranda", default=True),
    "gambar": st.Page(page_image, title="Gambar", url_path="gambar"),
    "teks": st.Page(page_text, title="Teks", url_path="teks"),
    "tabular": st.Page(page_tabular, title="Tabular", url_path="tabular"),
    "suara": st.Page(page_sound, title="Tebak Suara", url_path="suara"),
    "evaluasi": st.Page(page_eval, title="Evaluasi", url_path="evaluasi"),
}
nav = st.navigation(list(PAGES.values()), position="hidden")
if st.query_params.get("intro") == "0":
    st.session_state.intro_done = True
if not st.session_state.get("intro_done"):
    intro()
    st.stop()
nav.run()

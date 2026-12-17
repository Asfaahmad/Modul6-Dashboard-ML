"""Dashboard Modul 6 — deployment model Modul 5 (gambar, teks, tabular) + model tambahan.

Asfa Ahmad — 202310370311203 — Praktikum Machine Learning, Informatika UMM
Jalankan: pdm run streamlit run streamlit_app.py
"""
import html
import random

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

from core import inference as inf

st.set_page_config(page_title="Dashboard ML Modul 6 · Asfa Ahmad", page_icon="🧠", layout="wide")

INK, MUTED, OK, BAD, WARM, COOL = "#E9ECEF", "#9AA3AD", "#7FD3A8", "#F28B82", "#F6C177", "#8AB4F8"
BG, LINE, GLASS = "#101418", "rgba(255,255,255,0.12)", "rgba(255,255,255,0.05)"
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter+Tight:wght@300;400;500&family=Inter:wght@400;500;600&display=swap');
html, body, [class*="css"], .stMarkdown, p, li, label, textarea, input {{ font-family: 'Inter', sans-serif; }}
h1, h2, h3 {{ font-family: 'Inter Tight', sans-serif !important; font-weight: 400 !important; letter-spacing: -0.02em; }}
.stApp {{
  background:
    repeating-linear-gradient(90deg, rgba(255,255,255,0.035) 0 1px, transparent 1px 120px),
    radial-gradient(1100px 620px at 78% -8%, rgba(180,196,210,0.22), transparent 62%),
    radial-gradient(900px 560px at 6% 108%, rgba(120,140,160,0.16), transparent 60%), {BG};
  background-attachment: fixed;
}}
[data-testid="stSidebar"] {{ background: rgba(16,20,24,0.72); backdrop-filter: blur(18px); border-right: 1px solid {LINE}; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stHeaderActionElements"], .hero h1 a {{ display: none !important; }}
.block-container {{ padding-top: 2.4rem; max-width: 1180px; }}

/* ---------- tombol ---------- */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {{
  border-radius: 999px; border: 1px solid rgba(255,255,255,0.18); background: rgba(255,255,255,0.06);
  color: {INK}; padding: 0.5rem 1.15rem; min-height: 44px; font-weight: 500;
  transition: background .18s ease, border-color .18s ease, transform .18s ease;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
  background: rgba(255,255,255,0.14); border-color: rgba(255,255,255,0.4); color: #fff; transform: translateY(-1px);
}}
.stButton > button:focus-visible {{ outline: 2px solid {WARM}; outline-offset: 2px; }}
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {{
  background: {INK} !important; border-color: {INK} !important; color: #101418 !important; font-weight: 600 !important;
}}
[data-testid="stBaseButton-primary"] p {{ color: #101418 !important; }}
[data-testid="stBaseButton-primary"]:hover {{ background: #FFFFFF !important; }}
[data-testid="stBaseButton-pills"], [data-testid="stBaseButton-pillsActive"],
[data-testid="stBaseButton-segmented_control"], [data-testid="stBaseButton-segmented_controlActive"] {{ border-radius: 999px !important; }}
[data-testid="stBaseButton-pillsActive"], [data-testid="stBaseButton-segmented_controlActive"] {{
  background: {INK} !important; color: #101418 !important; border-color: {INK} !important;
}}
[data-testid="stBaseButton-pillsActive"] p, [data-testid="stBaseButton-segmented_controlActive"] p {{ color: #101418 !important; }}

/* ---------- blok konten ---------- */
.hero {{ border-top: 1px solid {LINE}; padding: 26px 0 28px; margin-bottom: 18px; }}
.hero .kicker {{ color: {MUTED}; font-size: .86rem; }}
.hero h1 {{ color: {INK}; margin: 10px 0 12px; font-size: clamp(2.2rem, 4.4vw, 3.7rem); line-height: 1.04; font-weight: 300 !important; max-width: 900px; }}
.hero p {{ color: #C3C9CF; max-width: 640px; margin: 0; font-size: 1.02rem; }}
a.card {{ display: block; text-decoration: none !important; background: {GLASS}; backdrop-filter: blur(14px);
  border: 1px solid {LINE}; border-radius: 20px; padding: 20px 22px; height: 100%; color: {INK} !important;
  transition: border-color .2s ease, background .2s ease, transform .2s ease; }}
a.card:hover {{ border-color: rgba(255,255,255,0.4); background: rgba(255,255,255,0.09); transform: translateY(-3px); }}
a.card .tag {{ display: inline-block; border: 1px solid {LINE}; color: #C3C9CF; border-radius: 999px; padding: 2px 10px; font-size: .74rem; }}
a.card .h {{ display: block; margin: 12px 0 2px; font-size: 1.15rem; color: {INK}; font-weight: 500; }}
a.card .sub {{ display: block; color: {MUTED}; font-size: .86rem; }}
a.card .metric {{ display: block; font-family: 'Inter Tight', sans-serif; font-size: 2.7rem; font-weight: 300; line-height: 1.1; margin-top: 16px; }}
a.card .go {{ margin-top: 14px; font-size: .9rem; color: #C3C9CF; display: flex; justify-content: space-between; align-items: center; }}
a.card .go span:last-child {{ transition: transform .2s ease; }}
a.card:hover .go span:last-child {{ transform: translateX(4px); color: #fff; }}
.result {{ background: {GLASS}; backdrop-filter: blur(14px); border: 1px solid {LINE}; border-radius: 20px; padding: 22px 24px; color: {INK}; }}
.result .label {{ font-family: 'Inter Tight', sans-serif; font-size: 2.6rem; font-weight: 300; line-height: 1.1; margin: 4px 0; }}
.result .conf {{ color: {MUTED}; font-size: .9rem; }}
.result .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 8px; vertical-align: 1px; }}
.meter {{ height: 6px; background: rgba(255,255,255,0.08); border-radius: 6px; margin-top: 14px; overflow: hidden; }}
.meter > div {{ height: 100%; border-radius: 6px; animation: grow .6s ease-out; }}
@keyframes grow {{ from {{ width: 0 }} }}
@media (prefers-reduced-motion: reduce) {{ .meter > div {{ animation: none; }} a.card, .stButton > button {{ transition: none; }} }}
.grid3 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); border-top: 1px solid {LINE}; margin-top: 8px; }}
.grid3 > div {{ padding: 18px 18px 6px 0; border-right: 1px solid {LINE}; }}
.grid3 > div:last-child {{ border-right: 0; }}
.grid3 .n {{ color: {MUTED}; font-size: .8rem; }}
.grid3 .t {{ color: {INK}; font-size: 1.02rem; margin: 4px 0 6px; }}
.grid3 .d {{ color: #AEB5BC; font-size: .9rem; }}
.words {{ line-height: 2.3; font-size: 1.05rem; }}
.words span {{ padding: 3px 6px; border-radius: 7px; margin-right: 2px; }}
.token {{ display: inline-block; border: 1px solid {LINE}; color: {INK}; border-radius: 999px; padding: 1px 9px; margin: 2px; font-family: monospace; font-size: .82rem; }}
.section-title {{ color: {INK}; font-family: 'Inter Tight', sans-serif; font-size: 1.5rem; font-weight: 300; margin: 30px 0 4px; }}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- helper
@st.cache_resource(show_spinner="Memuat model…")
def warm(name: str):
    return {"image": inf.image_model, "text": inf.text_session, "tabular": inf.tabular_model, "doodle": inf.doodle_model}[name]()


@st.cache_data
def meta(task: str) -> dict:
    return inf.load_meta(task)


def chart_layout(fig, height, **kw):
    kw.setdefault("margin", dict(l=8, r=8, t=36, b=8))
    fig.update_layout(height=height, plot_bgcolor="rgba(0,0,0,0)",
                      paper_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter", color=INK), **kw)
    fig.update_xaxes(gridcolor=LINE, zerolinecolor=LINE)
    fig.update_yaxes(gridcolor=LINE, zerolinecolor=LINE)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def prob_bar(probs: dict, color: str, height: int = 240):
    items = sorted(probs.items(), key=lambda kv: kv[1])
    top = max(probs.values())
    fig = go.Figure(go.Bar(x=[v * 100 for _, v in items], y=[k for k, _ in items], orientation="h",
                           marker_color=[color if v == top else "rgba(255,255,255,0.18)" for _, v in items],
                           text=[f"{v * 100:.1f}%" for _, v in items], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:.2f}%<extra></extra>"))
    chart_layout(fig, height, xaxis=dict(range=[0, 115], visible=False), margin=dict(l=8, r=40, t=8, b=8))


def result_box(label: str, conf: float, color: str, note: str = ""):
    st.markdown(f"""<div class="result"><div class="conf"><span class="dot" style="background:{color}"></span>Prediksi model</div>
    <div class="label">{html.escape(label)}</div><div class="conf">keyakinan {conf * 100:.1f}% {note}</div>
    <div class="meter"><div style="width:{conf * 100:.1f}%;background:{color}"></div></div></div>""",
                unsafe_allow_html=True)


def hero(kicker: str, title: str, text: str):
    st.markdown(f'<div class="hero"><div class="kicker">{kicker}</div><h1>{title}</h1><p>{text}</p></div>',
                unsafe_allow_html=True)


# ---------------------------------------------------------------- beranda
def page_home():
    hero("Modul 6 / Web Model Deployment", "Empat model, satu dashboard",
         "Model gambar, teks, dan tabular dari Modul 5 dibawa keluar dari notebook dan bisa dicoba langsung di web, "
         "ditambah satu model baru: AI yang menebak coretan tanganmu.")
    cards = [
        ("Gambar", "Batu, gunting, kertas", "MobileNetV2", "image", "gambar"),
        ("Teks", "Sentimen ulasan produk", "RoBERTa (ONNX int8)", "text", "teks"),
        ("Tabular", "Pendapatan di atas $50K", "FT-Transformer", "tabular", "tabular"),
        ("Extra", "Tebak coretan tangan", "CNN, dataset Quick, Draw!", "doodle", "coretan"),
    ]
    cols = st.columns(4)
    for col, (tag, title, model, key, url) in zip(cols, cards):
        acc = meta(key)["test_accuracy"]
        col.markdown(f'<a class="card" href="./{url}" target="_self"><span class="tag">{tag}</span>'
                     f'<span class="h">{title}</span><span class="sub">{model}</span>'
                     f'<span class="metric">{acc * 100:.1f}%</span><span class="sub">akurasi data test</span>'
                     f'<span class="go"><span>Coba model</span><span>→</span></span></a>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Coba cepat tanpa pindah halaman</div>', unsafe_allow_html=True)
    quick = st.text_input("Ketik ulasan produk (bahasa Inggris), sentimennya langsung ditebak",
                          "battery died after a week, really disappointed")
    if quick.strip():
        warm("text")
        p = inf.predict_text(quick)
        lab = max(p, key=p.get)
        names = {"positive": "Positif", "neutral": "Netral", "negative": "Negatif"}
        colors = {"positive": OK, "neutral": "#C3C9CF", "negative": BAD}
        c1, c2 = st.columns([1, 1.3], gap="large")
        with c1:
            result_box(names[lab], p[lab], colors[lab])
        with c2:
            prob_bar({names[k]: v for k, v in p.items()}, colors[lab], 170)

    st.markdown(f"""<div class="section-title">Dari notebook ke web</div>
    <div class="grid3">
      <div><div class="n">1. Latih &amp; simpan</div><div class="t">Colab dengan GPU</div>
      <div class="d">MobileNetV2 dan CNN disimpan sebagai .keras, FT-Transformer sebagai bobot + JSON preprocessing,
      RoBERTa sebagai ONNX int8.</div></div>
      <div><div class="n">2. Muat sekali</div><div class="t">st.cache_resource</div>
      <div class="d">Tiap model dimuat satu kali saat pertama dipakai, lalu dipakai ulang untuk semua pengunjung.</div></div>
      <div><div class="n">3. Proses sama seperti training</div><div class="t">Preprocessing identik</div>
      <div class="d">Resize 224, tokenizer RoBERTa, encoder + scaler + log1p, dan bitmap 28×28, persis seperti di notebook.</div></div>
    </div>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- gambar
def page_image():
    m = meta("image")
    hero("Task 1 / Klasifikasi gambar", "Batu, gunting, atau kertas?",
         f"MobileNetV2 hasil transfer learning ImageNet. Akurasi data test {m['test_accuracy'] * 100:.1f}%.")
    names = {"rock": "Batu", "paper": "Kertas", "scissors": "Gunting"}
    src = st.segmented_control("Sumber gambar", ["Contoh data test", "Upload foto", "Kamera"], default="Contoh data test")
    left, right = st.columns([1, 1], gap="large")
    img, truth = None, None
    with left:
        if src == "Upload foto":
            f = st.file_uploader("Upload foto tangan", type=["png", "jpg", "jpeg", "webp"])
            img = Image.open(f) if f else None
        elif src == "Kamera":
            f = st.camera_input("Foto gestur tanganmu")
            img = Image.open(f) if f else None
        else:
            samples = sorted((inf.MODEL_DIR / "image" / "samples").glob("*.jpg"))
            if "img_pick" not in st.session_state:
                st.session_state.img_pick = 0
            st.caption("Klik salah satu gambar untuk ditebak")
            grid = st.columns(3)
            for i, p in enumerate(samples):
                with grid[i % 3]:
                    st.image(Image.open(p).resize((150, 150)), width="stretch")
                    picked = st.session_state.img_pick == i
                    if st.button("Dipilih" if picked else "Tebak", key=f"pick{i}", width="stretch",
                                 type="primary" if picked else "secondary"):
                        st.session_state.img_pick = i
                        st.rerun()
            path = samples[st.session_state.img_pick]
            img, truth = Image.open(path), names.get(path.stem.split("_")[0])
    with right:
        if img is None:
            st.info("Pilih sumber gambar, lalu upload atau ambil foto.")
            return
        if src != "Contoh data test":
            st.image(img, width="stretch")
        warm("image")
        probs = inf.predict_image(img)
        label = max(probs, key=probs.get)
        note = ""
        if truth:
            note = "· label asli " + truth + (" ✓" if names[label] == truth else " ✗")
        result_box(names.get(label, label), probs[label], WARM, note)
        prob_bar({names.get(k, k): v for k, v in probs.items()}, WARM, 200)
        st.caption("Model dilatih dengan gambar tangan berlatar putih polos. Foto asli dengan latar ramai bisa membuat "
                   "prediksi meleset, dan ini bahan menarik untuk dibahas.")


# ---------------------------------------------------------------- teks
def word_importance(text: str, target: int) -> list[tuple[str, float]]:
    """Leave-one-out: seberapa besar peluang kelas tebakan turun kalau satu kata dihapus."""
    words = inf.clean_text(text).split()[:40]
    variants = [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
    P = inf.predict_texts([" ".join(words)] + variants)
    base = P[0, target]
    return [(w, float(base - P[i + 1, target])) for i, w in enumerate(words)]


def page_text():
    m = meta("text")
    hero("Task 2 / Klasifikasi teks", "Ulasan ini positif, netral, atau negatif?",
         f"RoBERTa sentimen yang di-fine-tune. Akurasi test {m['test_accuracy'] * 100:.1f}% "
         f"(sebelum fine-tuning {m['accuracy_before_finetune'] * 100:.1f}%).")
    colors = {"positive": OK, "neutral": "#C3C9CF", "negative": BAD}
    names = {"positive": "Positif", "neutral": "Netral", "negative": "Negatif"}
    tab1, tab2 = st.tabs(["Satu ulasan", "Banyak ulasan (CSV)"])
    with tab1:
        examples = {
            "Kecewa": "the keyboard stopped working after two days, very disappointed",
            "Puas": "this mouse works perfectly and the battery lasts long",
            "Datar": "it is a laptop stand, it holds the laptop",
            "Campur": "great sound for the price but the cable feels cheap",
        }
        pick = st.pills("Contoh ulasan", list(examples), default="Kecewa")
        if "txt_src" not in st.session_state or st.session_state.txt_src != pick:
            st.session_state.txt_src = pick
            if pick:
                st.session_state.txt = examples[pick]
        text = st.text_area("Atau tulis ulasanmu sendiri (bahasa Inggris)", key="txt", height=100)
        if text.strip():
            warm("text")
            probs = inf.predict_text(text)
            label = max(probs, key=probs.get)
            c1, c2 = st.columns([1, 1.2], gap="large")
            with c1:
                result_box(names[label], probs[label], colors[label])
            with c2:
                prob_bar({names[k]: v for k, v in probs.items()}, colors[label], 190)

            st.markdown('<div class="section-title">Kata mana yang paling menentukan?</div>', unsafe_allow_html=True)
            st.caption(f"Tiap kata dihapus satu per satu, lalu dilihat seberapa besar peluang **{names[label]}** "
                       "berubah. Warna terang = kata yang mendukung tebakan, biru = kata yang melawannya.")
            target = m["labels"].index(label)
            imp = word_importance(text, target)
            top = max([abs(v) for _, v in imp] + [1e-6])
            spans = []
            for w, v in imp:
                a = min(abs(v) / top, 1.0) * 0.85
                bg = f"rgba(246,193,119,{a:.2f})" if v > 0 else f"rgba(138,180,248,{a:.2f})"
                fg = "#101418" if a > 0.45 else INK
                spans.append(f'<span title="{v * 100:+.1f}%" style="background:{bg};color:{fg}">{html.escape(w)}</span>')
            st.markdown('<div class="words">' + " ".join(spans) + "</div>", unsafe_allow_html=True)
            with st.expander("Token yang dibaca RoBERTa"):
                st.markdown(" ".join(f'<span class="token">{html.escape(t)}</span>' for t in inf.text_tokens(text)),
                            unsafe_allow_html=True)
                st.caption("Ġ = penanda spasi di depan kata (byte-level BPE). <s> dan </s> = token awal dan akhir.")
    with tab2:
        f = st.file_uploader("Upload CSV berisi kolom teks ulasan", type=["csv"])
        if f:
            df = pd.read_csv(f)
            col = st.selectbox("Kolom teks", df.columns)
            if st.button("Analisis semua ulasan", type="primary"):
                warm("text")
                texts = df[col].fillna("").astype(str).tolist()[:500]
                bar = st.progress(0.0, text="Menganalisis…")
                P = []
                for i in range(0, len(texts), 32):
                    P.append(inf.predict_texts(texts[i:i + 32]))
                    bar.progress(min(1.0, (i + 32) / len(texts)), text=f"Menganalisis {min(i + 32, len(texts))}/{len(texts)} ulasan")
                P = np.concatenate(P)
                out = df.head(len(texts)).copy()
                out["prediksi"] = [names[m["labels"][i]] for i in P.argmax(1)]
                out["keyakinan"] = P.max(1).round(3)
                counts = out["prediksi"].value_counts()
                fig = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=0.6,
                                       marker=dict(colors=[{"Positif": OK, "Netral": "#C3C9CF", "Negatif": BAD}[k]
                                                           for k in counts.index])))
                chart_layout(fig, 300, title="Komposisi sentimen")
                st.dataframe(out, width="stretch")
                st.download_button("Unduh hasil (CSV)", out.to_csv(index=False), "hasil_sentimen.csv", "text/csv")


# ---------------------------------------------------------------- tabular
def page_tabular():
    m, p = meta("tabular"), inf.tabular_prep()
    hero("Task 3 / Klasifikasi tabular", "Apakah pendapatannya di atas $50K per tahun?",
         f"FT-Transformer dengan pre-training self-supervised. Akurasi test {m['test_accuracy'] * 100:.1f}%, "
         f"macro F1 {m['macro_f1']:.3f}. Geser nilainya, prediksi berubah langsung.")
    labels = {"age": "Umur", "workclass": "Jenis pekerjaan", "fnlwgt": "Bobot sensus (fnlwgt)",
              "educational-num": "Lama pendidikan (level 1–16)", "marital-status": "Status pernikahan",
              "occupation": "Pekerjaan", "relationship": "Hubungan keluarga", "race": "Ras", "gender": "Jenis kelamin",
              "capital-gain": "Capital gain ($)", "capital-loss": "Capital loss ($)", "hours-per-week": "Jam kerja/minggu",
              "native-country": "Negara asal"}
    examples = m.get("examples", [])
    if "tab_row" not in st.session_state:
        st.session_state.tab_row = dict(examples[0]) if examples else {}
    c_a, c_b = st.columns([1, 3])
    if c_a.button("Isi contoh data asli", width="stretch"):
        st.session_state.tab_row = dict(random.choice(examples))
        for f in p["features"]:
            st.session_state.pop(f"in_{f}", None)
        st.rerun()
    row = st.session_state.tab_row
    if row.get(p["target"]) is not None:
        c_b.caption(f"Contoh dari data asli, label sebenarnya: **{'>$50K' if int(row[p['target']]) == 1 else '≤$50K'}**")

    left, right = st.columns([1.25, 1], gap="large")
    vals = {}
    with left:
        g = st.columns(2)
        for i, f in enumerate(p["features"]):
            with g[i % 2]:
                if f in p["cat_cols"]:
                    opts = p["encoders"][f]
                    cur = row.get(f) if row.get(f) in opts else opts[0]
                    vals[f] = st.selectbox(labels.get(f, f), opts, index=opts.index(cur), key=f"in_{f}")
                else:
                    lo, hi, med = (int(x) for x in p["num_ranges"][f])
                    cur = int(row.get(f, med) if row.get(f) is not None else med)
                    if f in ("age", "educational-num", "hours-per-week"):
                        vals[f] = st.slider(labels.get(f, f), lo, hi, cur, key=f"in_{f}")
                    else:
                        vals[f] = st.number_input(labels.get(f, f), lo, hi, cur, step=1, key=f"in_{f}")
    with right:
        warm("tabular")
        prob = float(inf.predict_tabular([vals])[0])
        hi_ = prob > 0.5
        result_box(">$50K" if hi_ else "≤$50K", prob if hi_ else 1 - prob, OK if hi_ else COOL)
        fig = go.Figure(go.Indicator(mode="gauge+number", value=prob * 100, number=dict(suffix="%", font=dict(size=40)),
                                     title=dict(text="Peluang >$50K", font=dict(size=14)),
                                     gauge=dict(axis=dict(range=[0, 100], tickcolor=MUTED), bar=dict(color=WARM),
                                                bgcolor="rgba(255,255,255,0.05)", borderwidth=0,
                                                threshold=dict(line=dict(color=INK, width=2), value=50))))
        chart_layout(fig, 230, margin=dict(l=20, r=20, t=40, b=0))
        num_opts = [f for f in p["num_cols"] if f != "fnlwgt"]
        f = st.selectbox("Simulasi what-if: ubah satu fitur", num_opts, format_func=lambda x: labels.get(x, x),
                         index=num_opts.index("educational-num"))
        lo, hi, _ = p["num_ranges"][f]
        xs = np.linspace(lo, min(hi, 100000 if "capital" in f else hi), 30)
        probs = inf.predict_tabular([{**vals, f: x} for x in xs])
        fig = go.Figure(go.Scatter(x=xs, y=probs * 100, mode="lines", line=dict(color=WARM, width=3),
                                   hovertemplate="%{x:.0f} → %{y:.1f}%<extra></extra>"))
        fig.add_hline(y=50, line_dash="dot", line_color=MUTED)
        fig.add_vline(x=vals[f], line_color=INK)
        chart_layout(fig, 240, yaxis_title="P(>50K) %", xaxis_title=labels.get(f, f), showlegend=False)


# ---------------------------------------------------------------- extra: coretan
def page_doodle():
    m = meta("doodle")
    n_total = f"{m['n_per_class'] * len(m['classes']):,}".replace(",", ".")
    hero("Extra model / Dataset baru", "Gambar sesuatu, AI menebaknya",
         f"CNN yang dilatih dari nol dengan {n_total} coretan Google Quick, Draw!. Akurasi test "
         f"{m['test_accuracy'] * 100:.1f}% (baseline MLP {m['baseline_mlp_accuracy'] * 100:.1f}%). "
         "Tebakan muncul otomatis setiap kamu selesai menarik garis.")
    if "challenge" not in st.session_state:
        st.session_state.challenge = random.choice(m["labels_id"])
    c1, c2 = st.columns([3, 1])
    c1.markdown(f'<div style="font-size:1.15rem">Tantangan: gambar <b style="color:{WARM}">{st.session_state.challenge}</b></div>',
                unsafe_allow_html=True)
    if c2.button("Ganti tantangan", width="stretch"):
        st.session_state.challenge = random.choice([x for x in m["labels_id"] if x != st.session_state.challenge])
        st.rerun()
    st.caption("Pilihan benda: " + ", ".join(m["labels_id"]))
    left, right = st.columns([1, 1], gap="large")
    with left:
        value = _doodle(key="doodle", default=None)
    with right:
        if not value:
            st.info("Mulai menggambar di kanvas. Tebakan langsung muncul di sini.")
            return
        warm("doodle")
        probs, arr = inf.predict_doodle(inf.image_from_data_url(value["png"]))
        if not probs:
            st.info("Kanvas kosong. Mulai menggambar.")
            return
        top = sorted(probs.items(), key=lambda kv: -kv[1])
        hit = top[0][0] == st.session_state.challenge
        result_box(top[0][0], top[0][1], OK if hit else WARM, "· tantangan berhasil!" if hit else "")
        prob_bar(dict(top[:5]), OK if hit else WARM, 210)
        with st.expander("Apa yang dilihat model? (28×28 piksel)"):
            st.image(Image.fromarray((arr * 255).astype("uint8")).resize((168, 168), Image.NEAREST))
            st.caption("Coretanmu dipotong, dibuat persegi, diperkecil ke 28×28, dan warnanya dibalik "
                       "agar sama dengan format data Quick, Draw!.")


# ---------------------------------------------------------------- evaluasi
def page_eval():
    hero("Evaluasi", "Seberapa bagus tiap model?",
         "Metrik data test, kurva training, dan confusion matrix. Arahkan kursor ke grafik untuk melihat angkanya.")
    rows = []
    for key, name in [("image", "Gambar / MobileNetV2"), ("text", "Teks / RoBERTa"),
                      ("tabular", "Tabular / FT-Transformer"), ("doodle", "Extra / CNN coretan")]:
        mm = meta(key)
        rows.append({"Model": name, "Akurasi test": mm["test_accuracy"],
                     "Macro F1": round(mm["report"]["macro avg"]["f1-score"], 4)})
    df = pd.DataFrame(rows)
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Akurasi", x=df["Model"], y=df["Akurasi test"] * 100, marker_color=WARM,
                         text=[f"{v * 100:.1f}" for v in df["Akurasi test"]], textposition="outside"))
    fig.add_trace(go.Bar(name="Macro F1", x=df["Model"], y=df["Macro F1"] * 100, marker_color=COOL,
                         text=[f"{v * 100:.1f}" for v in df["Macro F1"]], textposition="outside"))
    chart_layout(fig, 300, barmode="group", yaxis=dict(range=[0, 110], title="%"), legend=dict(orientation="h", y=1.15))

    choice = st.segmented_control("Lihat detail", ["Gambar", "Teks", "Tabular", "Extra"], default="Gambar")
    key = {"Gambar": "image", "Teks": "text", "Tabular": "tabular", "Extra": "doodle"}[choice or "Gambar"]
    mm = meta(key)
    labels = mm.get("class_names") or mm.get("labels_id") or ([l.capitalize() for l in mm["labels"]] if "labels" in mm
                                                              else ["≤50K", ">50K"])
    c1, c2 = st.columns(2, gap="large")
    with c1:
        h = mm["history"]
        fig = go.Figure()
        for k, color, dash in [("accuracy", COOL, None), ("val_accuracy", WARM, None),
                               ("loss", COOL, "dot"), ("val_loss", WARM, "dot")]:
            if k in h:
                fig.add_trace(go.Scatter(y=h[k], x=list(range(1, len(h[k]) + 1)), name=k,
                                         line=dict(color=color, dash=dash, width=2.5)))
        chart_layout(fig, 340, title="Kurva training", xaxis_title="Epoch", legend=dict(orientation="h", y=-0.3))
    with c2:
        cm = np.array(mm["confusion_matrix"])
        fig = go.Figure(go.Heatmap(z=cm, x=labels, y=labels, colorscale=[[0, "rgba(255,255,255,0.03)"], [1, "#C9D6E3"]],
                                   showscale=False, text=cm, texttemplate="%{text}", textfont=dict(size=13),
                                   hovertemplate="asli %{y} → prediksi %{x}: %{z}<extra></extra>"))
        chart_layout(fig, 340, title="Confusion matrix (baris = asli, kolom = prediksi)", yaxis=dict(autorange="reversed"))
    rep = pd.DataFrame(mm["report"]).T.drop(index=["accuracy"], errors="ignore")
    st.dataframe(rep.round(4), width="stretch")
    if key == "tabular" and "importance" in mm:
        imp = pd.Series(mm["importance"]).sort_values()
        fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=WARM))
        chart_layout(fig, 380, title="Fitur paling berpengaruh (permutation importance)")


# ---------------------------------------------------------------- kanvas (custom component) & navigasi
_doodle = components.declare_component("doodle_canvas", path=str(inf.MODEL_DIR.parent / "components" / "doodle_canvas"))

PAGES = {
    "page_home": st.Page(page_home, title="Beranda", icon="🏠", default=True),
    "page_image": st.Page(page_image, title="Gambar", icon="🖼️", url_path="gambar"),
    "page_text": st.Page(page_text, title="Teks", icon="💬", url_path="teks"),
    "page_tabular": st.Page(page_tabular, title="Tabular", icon="📊", url_path="tabular"),
    "page_doodle": st.Page(page_doodle, title="Extra: Tebak Coretan", icon="✏️", url_path="coretan"),
    "page_eval": st.Page(page_eval, title="Evaluasi Model", icon="📈", url_path="evaluasi"),
}
nav = st.navigation({"Dashboard": [PAGES["page_home"]],
                     "Model Modul 5": [PAGES["page_image"], PAGES["page_text"], PAGES["page_tabular"]],
                     "Model Tambahan": [PAGES["page_doodle"]],
                     "Analisis": [PAGES["page_eval"]]})
with st.sidebar:
    st.caption("Asfa Ahmad · 202310370311203  \nPraktikum Machine Learning · Informatika UMM")
nav.run()

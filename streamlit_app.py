"""Dashboard Modul 6 — deployment model Modul 5 (gambar, teks, tabular) + model tambahan.

Asfa Ahmad — 202310370311203 — Praktikum Machine Learning, Informatika UMM
Jalankan: pdm run streamlit run streamlit_app.py
"""
import random

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

from core import inference as inf

st.set_page_config(page_title="Dashboard ML Modul 6 · Asfa Ahmad", page_icon="🧠", layout="wide")

INK, ACCENT, MUTED, OK, BAD, BLUE = "#E9ECEF", "#FFFFFF", "#9AA3AD", "#7FD3A8", "#F28B82", "#8AB4F8"
BG, LINE, GLASS = "#101418", "rgba(255,255,255,0.12)", "rgba(255,255,255,0.05)"
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter+Tight:wght@300;400;500;600&family=Inter:wght@400;500&display=swap');
html, body, [class*="css"], .stMarkdown, p, li, label, .stTextArea textarea {{ font-family: 'Inter', sans-serif; }}
h1, h2, h3, .big {{ font-family: 'Inter Tight', sans-serif !important; font-weight: 400 !important; letter-spacing: -0.02em; }}
.stApp {{
  background:
    repeating-linear-gradient(90deg, rgba(255,255,255,0.035) 0 1px, transparent 1px 120px),
    radial-gradient(1100px 620px at 78% -8%, rgba(180,196,210,0.22), transparent 62%),
    radial-gradient(900px 560px at 6% 108%, rgba(120,140,160,0.16), transparent 60%),
    {BG};
  background-attachment: fixed;
}}
[data-testid="stSidebar"] {{ background: rgba(16,20,24,0.72); backdrop-filter: blur(18px); border-right: 1px solid {LINE}; }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2.4rem; max-width: 1180px; }}
.hero {{ border-top: 1px solid {LINE}; padding: 28px 0 30px; margin-bottom: 22px; }}
.hero .kicker {{ color: {MUTED}; font-size: .86rem; }}
.hero h1 {{ color: {INK}; margin: 10px 0 12px; font-size: clamp(2.3rem, 4.6vw, 3.9rem); line-height: 1.04; font-weight: 300 !important; max-width: 900px; }}
.hero p {{ color: #C3C9CF; max-width: 640px; margin: 0; font-size: 1.02rem; }}
.card {{ background: {GLASS}; backdrop-filter: blur(14px); border: 1px solid {LINE}; border-radius: 18px; padding: 20px 22px; height: 100%; }}
.card h3 {{ margin: 6px 0 4px; font-size: 1.15rem; color: {INK}; }}
.card .metric {{ font-family: 'Inter Tight', sans-serif; font-size: 2.6rem; font-weight: 300; color: {INK}; line-height: 1.1; margin-top: 14px; }}
.card .sub {{ color: {MUTED}; font-size: .86rem; }}
.tag {{ display: inline-block; border: 1px solid {LINE}; color: #C3C9CF; border-radius: 999px; padding: 2px 10px; font-size: .74rem; }}
.result {{ background: {GLASS}; backdrop-filter: blur(14px); border: 1px solid {LINE}; border-radius: 18px; padding: 22px 24px; color: {INK}; }}
.result .label {{ font-family: 'Inter Tight', sans-serif; font-size: 2.6rem; font-weight: 300; line-height: 1.1; margin: 4px 0; }}
.result .conf {{ color: {MUTED}; font-size: .9rem; }}
.result .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 8px; vertical-align: 2px; }}
.grid3 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); border-top: 1px solid {LINE}; margin-top: 8px; }}
.grid3 > div {{ padding: 18px 18px 6px 0; border-right: 1px solid {LINE}; }}
.grid3 > div:last-child {{ border-right: 0; }}
.grid3 .n {{ color: {MUTED}; font-size: .8rem; }}
.grid3 .t {{ color: {INK}; font-size: 1.02rem; margin: 4px 0 6px; }}
.grid3 .d {{ color: #AEB5BC; font-size: .9rem; }}
.token {{ display: inline-block; border: 1px solid {LINE}; color: {INK}; border-radius: 999px; padding: 1px 9px; margin: 2px; font-family: monospace; font-size: .82rem; }}
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {{ border-radius: 999px; }}
[data-testid="stPageLink"] a {{ border-radius: 999px; }}
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {{ color: #101418 !important; font-weight: 600; }}
[data-testid="stBaseButton-primary"] p, [data-testid="stBaseButton-primaryFormSubmit"] p {{ color: #101418 !important; }}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- helper
@st.cache_resource(show_spinner="Memuat model…")
def warm(name: str):
    return {"image": inf.image_model, "text": inf.text_session, "tabular": inf.tabular_model, "doodle": inf.doodle_model}[name]()


@st.cache_data
def meta(task: str) -> dict:
    return inf.load_meta(task)


def prob_bar(probs: dict, color: str = ACCENT, height: int = 260):
    items = sorted(probs.items(), key=lambda kv: kv[1])
    fig = go.Figure(go.Bar(x=[v * 100 for _, v in items], y=[k for k, _ in items], orientation="h",
                           marker_color=[color if v == max(probs.values()) else "rgba(255,255,255,0.18)" for _, v in items],
                           text=[f"{v * 100:.1f}%" for _, v in items], textposition="outside", cliponaxis=False))
    fig.update_layout(height=height, margin=dict(l=8, r=40, t=8, b=8), xaxis=dict(range=[0, 112], visible=False),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter", size=14, color=INK))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def result_box(label: str, conf: float, color: str, note: str = ""):
    st.markdown(f"""<div class="result"><div class="conf"><span class="dot" style="background:{color}"></span>Prediksi model</div>
    <div class="label">{label}</div><div class="conf">keyakinan {conf * 100:.1f}% {note}</div></div>""",
                unsafe_allow_html=True)


def hero(eyebrow: str, title: str, text: str):
    st.markdown(f'<div class="hero"><div class="kicker">{eyebrow}</div><h1>{title}</h1><p>{text}</p></div>',
                unsafe_allow_html=True)


# ---------------------------------------------------------------- halaman
def page_home():
    hero("Modul 6 · Web Model Deployment", "Empat model, satu dashboard",
         "Model gambar, teks, dan tabular dari Modul 5 dibawa keluar dari notebook dan bisa dicoba langsung di web, "
         "ditambah satu model baru: AI yang menebak coretan tanganmu.")
    cards = [
        ("Gambar", "Batu · Gunting · Kertas", "MobileNetV2", meta("image")["test_accuracy"], "akurasi test", "page_image"),
        ("Teks", "Sentimen ulasan produk", "RoBERTa (ONNX int8)", meta("text")["test_accuracy"], "akurasi test", "page_text"),
        ("Tabular", "Pendapatan > $50K", "FT-Transformer", meta("tabular")["test_accuracy"], "akurasi test", "page_tabular"),
        ("Extra", "Tebak coretan tangan", "CNN · Quick, Draw!", meta("doodle")["test_accuracy"], "akurasi test", "page_doodle"),
    ]
    cols = st.columns(4)
    for col, (tag, title, model, acc, sub, key) in zip(cols, cards):
        with col:
            st.markdown(f'<div class="card"><span class="tag">{tag}</span><h3>{title}</h3>'
                        f'<div class="sub">{model}</div><div class="metric">{acc * 100:.1f}%</div>'
                        f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)
            st.page_link(PAGES[key], label="Coba model →")
    st.write("")
    st.markdown(f"""<div style="margin-top:34px;color:{INK};font-family:'Inter Tight',sans-serif;font-size:1.6rem;font-weight:300">
    Dari notebook ke web</div>
    <div class="grid3">
      <div><div class="n">1. Latih &amp; simpan</div><div class="t">Colab dengan GPU</div>
      <div class="d">MobileNetV2 dan CNN disimpan sebagai .keras, FT-Transformer sebagai bobot + JSON preprocessing,
      RoBERTa sebagai ONNX int8.</div></div>
      <div><div class="n">2. Muat sekali</div><div class="t">st.cache_resource</div>
      <div class="d">Tiap model dimuat satu kali saat pertama dipakai, lalu dipakai ulang untuk semua pengunjung.</div></div>
      <div><div class="n">3. Proses sama seperti training</div><div class="t">Preprocessing identik</div>
      <div class="d">Resize 224, tokenizer RoBERTa, encoder + scaler + log1p, dan bitmap 28×28, persis seperti di notebook.</div></div>
    </div>""", unsafe_allow_html=True)


def page_image():
    m = meta("image")
    hero("Task 1 · Klasifikasi gambar", "Batu, gunting, atau kertas?",
         f"MobileNetV2 hasil transfer learning ImageNet. Akurasi data test {m['test_accuracy'] * 100:.1f}%.")
    left, right = st.columns([1, 1], gap="large")
    with left:
        src = st.radio("Sumber gambar", ["Contoh data test", "Upload", "Kamera"], horizontal=True)
        img = None
        if src == "Upload":
            f = st.file_uploader("Upload foto tangan", type=["png", "jpg", "jpeg", "webp"])
            img = Image.open(f) if f else None
        elif src == "Kamera":
            f = st.camera_input("Foto gestur tanganmu")
            img = Image.open(f) if f else None
        else:
            samples = sorted((inf.MODEL_DIR / "image" / "samples").glob("*.jpg"))
            if "img_pick" not in st.session_state:
                st.session_state.img_pick = 0
            if st.button("🎲 Ambil gambar acak"):
                st.session_state.img_pick = random.randrange(len(samples))
            path = samples[st.session_state.img_pick]
            img = Image.open(path)
            st.caption(f"Label asli: **{path.stem.split('_')[0]}**")
        if img is not None:
            st.image(img, use_container_width=True)
    with right:
        if img is None:
            st.info("Pilih atau upload gambar dulu.")
            return
        warm("image")
        probs = inf.predict_image(img)
        label = max(probs, key=probs.get)
        names = {"rock": "Batu ✊", "paper": "Kertas ✋", "scissors": "Gunting ✌️"}
        result_box(names.get(label, label), probs[label], INK)
        prob_bar({names.get(k, k): v for k, v in probs.items()})
        st.caption("Model dilatih dengan gambar tangan berlatar putih polos. Foto asli dengan latar ramai bisa membuat "
                   "prediksi meleset, dan ini bahan menarik untuk dibahas.")


def page_text():
    m = meta("text")
    hero("Task 2 · Klasifikasi teks", "Ulasan ini positif, netral, atau negatif?",
         f"RoBERTa sentimen yang di-fine-tune. Akurasi test {m['test_accuracy'] * 100:.1f}% "
         f"(sebelum fine-tuning {m['accuracy_before_finetune'] * 100:.1f}%).")
    tab1, tab2 = st.tabs(["Satu ulasan", "Banyak ulasan (CSV)"])
    colors = {"positive": OK, "neutral": "#C3C9CF", "negative": BAD}
    names = {"positive": "Positif", "neutral": "Netral", "negative": "Negatif"}
    with tab1:
        ex = [e["ulasan"] for e in m.get("examples", [])][:6]
        if "txt" not in st.session_state:
            st.session_state.txt = "the keyboard stopped working after two days, very disappointed"
        cols = st.columns(3)
        for i, e in enumerate(ex[:3]):
            if cols[i].button(e[:42] + "…", key=f"ex{i}", use_container_width=True):
                st.session_state.txt = e
        text = st.text_area("Tulis ulasan (bahasa Inggris)", key="txt", height=110)
        if text.strip():
            warm("text")
            probs = inf.predict_text(text)
            label = max(probs, key=probs.get)
            c1, c2 = st.columns([1, 1], gap="large")
            with c1:
                result_box(names[label], probs[label], colors[label])
            with c2:
                prob_bar({names[k]: v for k, v in probs.items()}, colors[label], 200)
            with st.expander("Bagaimana RoBERTa membaca kalimat ini? (token)"):
                st.markdown(" ".join(f'<span class="token">{t}</span>' for t in inf.text_tokens(text)),
                            unsafe_allow_html=True)
                st.caption("Ġ = penanda spasi di depan kata (byte-level BPE). <s> dan </s> = token awal & akhir.")
    with tab2:
        f = st.file_uploader("Upload CSV berisi kolom teks ulasan", type=["csv"])
        if f:
            df = pd.read_csv(f)
            col = st.selectbox("Kolom teks", df.columns)
            if st.button("Analisis semua ulasan", type="primary"):
                warm("text")
                texts = df[col].fillna("").astype(str).tolist()[:500]
                with st.spinner(f"Menganalisis {len(texts)} ulasan…"):
                    P = inf.predict_texts(texts)
                out = df.head(len(texts)).copy()
                out["prediksi"] = [names[m["labels"][i]] for i in P.argmax(1)]
                out["keyakinan"] = P.max(1).round(3)
                st.bar_chart(out["prediksi"].value_counts())
                st.dataframe(out, use_container_width=True)
                st.download_button("Unduh hasil (CSV)", out.to_csv(index=False), "hasil_sentimen.csv", "text/csv")


def page_tabular():
    m, p = meta("tabular"), inf.tabular_prep()
    hero("Task 3 · Klasifikasi tabular", "Apakah pendapatannya di atas $50K per tahun?",
         f"FT-Transformer dengan pre-training self-supervised. Akurasi test {m['test_accuracy'] * 100:.1f}%, "
         f"macro F1 {m['macro_f1']:.3f}.")
    examples = m.get("examples", [])
    if "tab_row" not in st.session_state:
        st.session_state.tab_row = {f: (examples[0].get(f) if examples else None) for f in p["features"]}
    if st.button("🎲 Isi dengan contoh data asli"):
        st.session_state.tab_row = dict(random.choice(examples))
        for f in p["features"]:
            st.session_state.pop(f"in_{f}", None)
    row = st.session_state.tab_row
    labels = {"age": "Umur", "workclass": "Jenis pekerjaan", "fnlwgt": "Bobot sensus (fnlwgt)",
              "educational-num": "Lama pendidikan (level 1–16)", "marital-status": "Status pernikahan",
              "occupation": "Pekerjaan", "relationship": "Hubungan keluarga", "race": "Ras", "gender": "Jenis kelamin",
              "capital-gain": "Capital gain ($)", "capital-loss": "Capital loss ($)", "hours-per-week": "Jam kerja/minggu",
              "native-country": "Negara asal"}
    with st.form("tab_form"):
        cols = st.columns(3)
        vals = {}
        for i, f in enumerate(p["features"]):
            with cols[i % 3]:
                if f in p["cat_cols"]:
                    opts = p["encoders"][f]
                    cur = row.get(f) if row.get(f) in opts else opts[0]
                    vals[f] = st.selectbox(labels.get(f, f), opts, index=opts.index(cur), key=f"in_{f}")
                else:
                    lo, hi, med = p["num_ranges"][f]
                    cur = row.get(f, med)
                    vals[f] = st.number_input(labels.get(f, f), min_value=int(lo), max_value=int(hi),
                                              value=int(cur if cur is not None else med), step=1, key=f"in_{f}")
        submitted = st.form_submit_button("Prediksi", type="primary", use_container_width=True)
    if submitted or "tab_last" in st.session_state:
        st.session_state.tab_last = vals
        warm("tabular")
        prob = float(inf.predict_tabular([vals])[0])
        c1, c2 = st.columns([1, 1.3], gap="large")
        with c1:
            hi_ = prob > 0.5
            result_box(">$50K" if hi_ else "≤$50K", prob if hi_ else 1 - prob, OK if hi_ else INK)
            if "income_>50K" in row and row.get("income_>50K") is not None:
                st.caption(f"Label asli contoh ini: **{'>$50K' if int(row['income_>50K']) == 1 else '≤$50K'}**")
        with c2:
            num_opts = [f for f in p["num_cols"] if f != "fnlwgt"]
            f = st.selectbox("Simulasi *what-if*: ubah satu fitur", num_opts,
                             format_func=lambda x: labels.get(x, x), index=num_opts.index("educational-num"))
            lo, hi, _ = p["num_ranges"][f]
            xs = np.linspace(lo, min(hi, 100000 if "capital" in f else hi), 30)
            probs = inf.predict_tabular([{**vals, f: x} for x in xs])
            fig = go.Figure(go.Scatter(x=xs, y=probs * 100, mode="lines", line=dict(color="#F6C177", width=3)))
            fig.add_hline(y=50, line_dash="dot", line_color=MUTED)
            fig.add_vline(x=vals[f], line_color=INK)
            fig.update_layout(height=260, margin=dict(l=8, r=8, t=30, b=8), yaxis_title="P(>50K) %",
                              xaxis_title=labels.get(f, f), title="Bagaimana peluang berubah?",
                              plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font=dict(color=INK),
                              xaxis=dict(gridcolor=LINE), yaxis=dict(gridcolor=LINE))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def page_doodle():
    m = meta("doodle")
    n_total = f"{m['n_per_class'] * len(m['classes']):,}".replace(",", ".")
    hero("Extra model · Dataset baru", "Gambar sesuatu, AI menebaknya",
         f"CNN yang dilatih dari nol dengan {n_total} coretan Google Quick, Draw!. "
         f"Akurasi test {m['test_accuracy'] * 100:.1f}% (baseline MLP {m['baseline_mlp_accuracy'] * 100:.1f}%).")
    st.markdown("Pilihan benda: " + " · ".join(f"**{x}**" for x in m["labels_id"]))
    left, right = st.columns([1, 1], gap="large")
    with left:
        value = doodle_canvas(key="doodle")
    with right:
        if not value:
            st.info("Gambar di kanvas lalu tekan **Tebak gambarku**.")
            return
        warm("doodle")
        probs, arr = inf.predict_doodle(inf.image_from_data_url(value["png"]))
        if not probs:
            st.warning("Kanvas masih kosong.")
            return
        top = sorted(probs.items(), key=lambda kv: -kv[1])
        result_box(top[0][0], top[0][1], "#F6C177", "· menurut CNN")
        prob_bar(dict(top[:5]), "#F6C177", 230)
        with st.expander("Apa yang dilihat model? (28×28 piksel)"):
            st.image(Image.fromarray((arr * 255).astype("uint8")).resize((168, 168), Image.NEAREST))
            st.caption("Coretanmu dipotong, dibuat persegi, diperkecil ke 28×28, dan warnanya dibalik "
                       "agar sama dengan format data Quick, Draw!.")


def page_eval():
    hero("Evaluasi", "Seberapa bagus tiap model?", "Metrik data test, kurva training, dan confusion matrix.")
    rows = []
    for key, name in [("image", "Gambar · MobileNetV2"), ("text", "Teks · RoBERTa"),
                      ("tabular", "Tabular · FT-Transformer"), ("doodle", "Extra · CNN coretan")]:
        mm = meta(key)
        rows.append({"Model": name, "Akurasi test": mm["test_accuracy"],
                     "Macro F1": round(mm["report"]["macro avg"]["f1-score"], 4)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    choice = st.segmented_control("Lihat detail", ["Gambar", "Teks", "Tabular", "Extra"], default="Gambar")
    key = {"Gambar": "image", "Teks": "text", "Tabular": "tabular", "Extra": "doodle"}[choice or "Gambar"]
    mm = meta(key)
    labels = mm.get("class_names") or mm.get("labels_id") or ([l.capitalize() for l in mm["labels"]] if "labels" in mm
                                                              else ["≤50K", ">50K"])
    c1, c2 = st.columns(2, gap="large")
    with c1:
        h = mm["history"]
        fig = go.Figure()
        for k, color, dash in [("accuracy", "#8AB4F8", None), ("val_accuracy", "#F6C177", None),
                               ("loss", "#8AB4F8", "dot"), ("val_loss", "#F6C177", "dot")]:
            if k in h:
                fig.add_trace(go.Scatter(y=h[k], x=list(range(1, len(h[k]) + 1)), name=k,
                                         line=dict(color=color, dash=dash, width=2.5)))
        fig.update_layout(height=340, title="Kurva training", xaxis_title="Epoch", margin=dict(l=8, r=8, t=40, b=8),
                          plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-0.3),
                          font=dict(color=INK), xaxis=dict(gridcolor=LINE), yaxis=dict(gridcolor=LINE))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with c2:
        cm = np.array(mm["confusion_matrix"])
        fig = go.Figure(go.Heatmap(z=cm, x=labels, y=labels, colorscale=[[0, "rgba(255,255,255,0.03)"], [1, "#C9D6E3"]], showscale=False,
                                   text=cm, texttemplate="%{text}", textfont=dict(size=13)))
        fig.update_layout(height=340, title="Confusion matrix (baris = asli, kolom = prediksi)",
                          yaxis=dict(autorange="reversed"), margin=dict(l=8, r=8, t=40, b=8),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color=INK))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    rep = pd.DataFrame(mm["report"]).T.drop(index=["accuracy"], errors="ignore")
    st.dataframe(rep.round(4), use_container_width=True)
    if key == "tabular" and "importance" in mm:
        imp = pd.Series(mm["importance"]).sort_values()
        st.subheader("Fitur paling berpengaruh (permutation importance)")
        st.bar_chart(imp)


# ---------------------------------------------------------------- kanvas (custom component)
_doodle = components.declare_component("doodle_canvas", path=str(inf.MODEL_DIR.parent / "components" / "doodle_canvas"))


def doodle_canvas(key: str):
    return _doodle(key=key, default=None)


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

"""CSS global dashboard: tema gelap, sidebar cincin akurasi, animasi masuk, latar per halaman.

Semua class milik dashboard memakai awalan ``m6-`` supaya tidak bentrok dengan class bawaan Streamlit.
"""

INK, MUTED, SOFT = "#E9ECEF", "#9AA3AD", "#C3C9CF"
OK, BAD, WARM, COOL = "#7FD3A8", "#F28B82", "#F6C177", "#8AB4F8"
BG, LINE = "#101418", "rgba(255,255,255,0.12)"

FONTS = ("https://fonts.googleapis.com/css2?family=Inter+Tight:wght@100..700"
         "&family=Inter:wght@400;500;600&family=Recursive:slnt,wght,CASL@-15..0,300..800,0..1&display=swap")

CSS = """
@import url('__FONTS__');
:root { --m6-ink: #E9ECEF; --m6-muted: #9AA3AD; --m6-soft: #C3C9CF; --m6-warm: #F6C177; --m6-ok: #7FD3A8; --m6-bad: #F28B82; }
html, body, .stApp, .stMarkdown, p, li, label, textarea, input, button { font-family: 'Inter', system-ui, sans-serif; color: var(--m6-ink); }
.stApp { background: #101418; }
[data-testid="stHeader"] { background: transparent; pointer-events: none; }
[data-testid="stHeader"] * { pointer-events: none; }
[data-testid="stHeader"] button, [data-testid="stHeader"] button *, [data-testid="stHeader"] a, [data-testid="stHeader"] a * { pointer-events: auto; }
[data-testid="stHeaderActionElements"], [data-testid="stHeadingActionElements"] { display: none !important; }
[data-testid="stMainBlockContainer"] { padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1180px; position: relative; z-index: 1; }
[data-testid="stSidebarNav"] { display: none; }

/* ---------- tanpa sidebar: pil navigasi melayang di tengah atas ---------- */
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapseButton"] { display: none !important; }
[data-testid="stMainBlockContainer"] { padding-top: 5.2rem; }
.st-key-pill { position: fixed !important; top: 14px; left: 50%; transform: translateX(-50%); z-index: 999991; width: auto !important; max-width: calc(100vw - 24px);
  padding: 5px 6px; border-radius: 999px; background: rgba(14,17,20,0.66); backdrop-filter: blur(14px); border: 1px solid rgba(255,255,255,0.14);
  box-shadow: 0 10px 30px rgba(0,0,0,0.35); flex-wrap: nowrap !important; animation: none !important; }
.st-key-pill > div { width: auto !important; flex: 0 0 auto !important; }
.st-key-pill [data-testid="stPageLink"] a { border-radius: 999px; padding: 4px 14px 4px 6px; min-height: 36px; }
.st-key-pill [data-testid="stPageLink"] a:hover { background: rgba(255,255,255,0.08); }
.st-key-pill [data-testid="stPageLink"] a p { font-size: .85rem; color: #E9ECEF; white-space: nowrap; }
.st-key-pill [data-testid="stPageLink"] [data-testid="stIconMaterial"] { width: 28px; height: 28px; border-radius: 50%; background: #E9ECEF; color: #101418 !important;
  display: grid; place-items: center; font-size: 17px !important; }
.st-key-backbtn { position: fixed !important; top: 14px; left: 18px; z-index: 999991; width: auto !important; animation: none !important; }
.st-key-backbtn [data-testid="stPageLink"] a { border-radius: 999px; min-height: 46px; padding: 4px 18px 4px 10px; background: rgba(14,17,20,0.66); backdrop-filter: blur(14px);
  border: 1px solid rgba(255,255,255,0.18); box-shadow: 0 10px 30px rgba(0,0,0,0.35); transition: border-color .2s, transform .2s; }
.st-key-backbtn [data-testid="stPageLink"] a:hover { border-color: rgba(246,193,119,0.7); transform: translateX(-2px); }
.st-key-backbtn [data-testid="stPageLink"] a p { color: #E9ECEF; font-size: .85rem; white-space: nowrap; }
.st-key-backbtn [data-testid="stIconMaterial"] { color: #F6C177 !important; }
.m6-crumb { display: inline-block; padding: 0 12px; border-left: 1px solid rgba(255,255,255,0.18); color: #C3C9CF; font-size: .85rem; white-space: nowrap; }
.st-key-pill [data-testid="stPopover"] button { border: 0 !important; background: transparent !important; min-height: 36px; padding: 0 10px; border-radius: 999px; }
.st-key-pill [data-testid="stPopover"] button:hover { background: rgba(255,255,255,0.1) !important; }
[data-testid="stPopoverBody"] { background: rgba(14,17,20,0.94); border: 1px solid rgba(255,255,255,0.14); border-radius: 18px; }
[data-testid="stPopoverBody"] [data-testid="stPageLink"] a { border-radius: 12px; }
.st-key-etalase, .st-key-etalase iframe { border-radius: 26px; }
.st-key-quick_demo, .st-key-quick_live, .st-key-pipe { background: rgba(16,20,24,0.66); backdrop-filter: blur(12px); border: 1px solid rgba(255,255,255,0.1); border-radius: 22px; padding: 20px 22px; }
.st-key-quick_demo [data-testid="stBaseButton-pillsActive"] { position: relative; overflow: visible; }
.st-key-quick_demo [data-testid="stBaseButton-pillsActive"]::after { content: ""; position: absolute; right: -6px; bottom: -14px; width: 22px; height: 22px;
  background: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath d='M4 3l15 7-6.5 2L10 19z' fill='%23E9ECEF' stroke='%23101418' stroke-width='1.5' stroke-linejoin='round'/%3E%3C/svg%3E") no-repeat;
  animation: m6-click .9s ease-out both; filter: drop-shadow(0 4px 6px rgba(0,0,0,.6)); }
@keyframes m6-click { 0% { transform: translate(40px, 30px); opacity: 0; } 60% { transform: none; opacity: 1; } 75% { transform: scale(.85); } 100% { transform: none; } }
@media (max-width: 760px) { [data-testid="stHeader"] { display: none !important; } [data-testid="stMainBlockContainer"] { padding-top: 4.4rem; }
  .m6-crumb { display: none; }
  .st-key-backbtn { left: 10px; } .st-key-backbtn [data-testid="stPageLink"] a { padding: 4px 10px; } .st-key-backbtn [data-testid="stPageLink"] a p { display: none; }
  .st-key-pill { left: auto; right: 10px; transform: none; } }

/* ---------- tombol, pil, tab ---------- */
.stButton > button, .stDownloadButton > button {
  border-radius: 999px; border: 1px solid rgba(255,255,255,0.22); background: transparent; color: var(--m6-ink);
  min-height: 44px; padding: 0 1.2rem; font-weight: 500; transition: background .2s, border-color .2s, transform .2s;
}
.stButton > button:hover, .stDownloadButton > button:hover { border-color: rgba(246,193,119,0.6); color: #fff; transform: translateY(-1px); }
.stButton > button:focus-visible { outline: 2px solid var(--m6-warm); outline-offset: 2px; }
[data-testid="stBaseButton-primary"] { background: var(--m6-ink) !important; border-color: var(--m6-ink) !important; }
[data-testid="stBaseButton-primary"] p { color: #101418 !important; font-weight: 600; }
[data-testid="stBaseButton-pills"], [data-testid="stBaseButton-pillsActive"],
[data-testid="stBaseButton-segmented_control"], [data-testid="stBaseButton-segmented_controlActive"] { border-radius: 999px !important; min-height: 38px; }
[data-testid="stBaseButton-pillsActive"], [data-testid="stBaseButton-segmented_controlActive"] {
  background: var(--m6-ink) !important; border-color: var(--m6-ink) !important; }
[data-testid="stBaseButton-pillsActive"] p, [data-testid="stBaseButton-segmented_controlActive"] p { color: #101418 !important; }
.stTabs [role="tablist"] { gap: 4px; padding: 4px; border: 1px solid rgba(255,255,255,0.12) !important; border-radius: 999px; width: fit-content;
  background: rgba(16,20,24,0.6); max-width: 100%; overflow-x: auto; box-shadow: none !important; }
.stTabs [data-testid="stTab"] { border-radius: 999px; padding: 0 18px; min-height: 38px; color: var(--m6-soft); display: flex; align-items: center; transition: background .2s; }
.stTabs [data-testid="stTab"]:hover p { color: #fff; }
.stTabs [data-testid="stTab"][aria-selected="true"] { background: var(--m6-ink); }
.stTabs [data-testid="stTab"][aria-selected="true"] p { color: #101418 !important; font-weight: 600; }
.stTabs .react-aria-SelectionIndicator { display: none !important; }
.stTabs [role="tabpanel"] { padding-top: 1.2rem; animation: m6-enter .45s cubic-bezier(.2,.7,.2,1) both; }
[data-testid="stSlider"] [role="slider"] { background: var(--m6-warm); }
[data-testid="stExpander"] details { border-radius: 16px; border-color: rgba(255,255,255,0.12); background: rgba(16,20,24,0.6); }

/* ---------- animasi masuk halaman ---------- */
@keyframes m6-enter { from { opacity: 0; transform: translateY(18px); filter: blur(4px); } }
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > div { animation: m6-enter .55s cubic-bezier(.2,.7,.2,1) both; }
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > div:nth-child(2) { animation-delay: .08s; }
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > div:nth-child(3) { animation-delay: .16s; }
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > div:nth-child(4) { animation-delay: .24s; }
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > div:nth-child(5) { animation-delay: .32s; }
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > div:nth-child(n+6) { animation-delay: .4s; }

[data-testid="stSpinner"] { display: inline-flex; align-items: center; gap: 12px; padding: 12px 18px; border-radius: 999px; background: rgba(246,193,119,0.1);
  border: 1px solid rgba(246,193,119,0.35); color: #F6C177; }
[data-testid="stSpinner"] i { border-color: rgba(246,193,119,0.25) !important; border-top-color: #F6C177 !important; }

/* ---------- komponen dashboard ---------- */
.m6-card { background: rgba(16,20,24,0.66); backdrop-filter: blur(12px); border: 1px solid rgba(255,255,255,0.1); border-radius: 22px;
  padding: 22px; color: var(--m6-ink); box-sizing: border-box; }
.m6-k { font-size: .78rem; color: var(--m6-muted); }
.m6-hero { border-top: 1px solid rgba(255,255,255,0.12); padding-top: 20px; margin-bottom: 6px; }
@keyframes m6-ttl { from { font-weight: 100; letter-spacing: .06em; opacity: 0; } }
.m6-ttl { font-family: 'Inter Tight', sans-serif; font-weight: 300; font-size: clamp(2.1rem, 4.2vw, 3.2rem); line-height: 1.05;
  letter-spacing: -.01em; margin: 8px 0 10px; color: var(--m6-ink); text-wrap: balance; animation: m6-ttl 1s cubic-bezier(.2,.7,.2,1) both; }
.m6-ttl.m6-rec { font-family: 'Recursive', 'Inter Tight', sans-serif; font-weight: 400;
  animation: m6-ttl 1s cubic-bezier(.2,.7,.2,1) both, m6-wob 2.4s ease-in-out 1s infinite alternate; }
@keyframes m6-wob { from { font-variation-settings: "CASL" 0, "slnt" 0; } to { font-variation-settings: "CASL" 1, "slnt" -10; } }
.m6-lead { color: var(--m6-soft); max-width: 640px; line-height: 1.55; margin: 0; }
.m6-chip { display: inline-flex; align-items: center; gap: 6px; border-radius: 999px; padding: 3px 10px; font-size: .75rem; }
.m6-tag { border-radius: 6px; padding: 3px 8px; font-size: .74rem; border: 1px solid rgba(255,255,255,0.14); color: var(--m6-soft); background: rgba(255,255,255,0.03); }
.m6-live { color: #7FD3A8; background: rgba(127,211,168,0.1); }
@keyframes m6-livep { 0% { box-shadow: 0 0 0 0 rgba(127,211,168,.7); } 100% { box-shadow: 0 0 0 8px rgba(127,211,168,0); } }
.m6-dot { width: 7px; height: 7px; border-radius: 50%; background: #7FD3A8; animation: m6-livep 1.6s ease-out infinite; }
.m6-delta { color: #F6C177; background: rgba(246,193,119,0.12); }
.m6-track { height: 8px; border-radius: 99px; background: rgba(255,255,255,0.08); overflow: hidden; }
@keyframes m6-grow { from { width: 0; } }
.m6-fill { height: 100%; border-radius: 99px; animation: m6-grow .8s cubic-bezier(.2,.7,.2,1) both; }
.m6-big { font-family: 'Inter Tight', sans-serif; font-weight: 300; }
@property --m6n { syntax: '<integer>'; initial-value: 0; inherits: false; }
@keyframes m6-cnt { from { --m6n: 0; } }
.m6-cnt { counter-reset: m6n var(--m6n); animation: m6-cnt 1.3s cubic-bezier(.2,.7,.2,1) both; font-variant-numeric: tabular-nums; }
.m6-cnt::before { content: counter(m6n); }
@keyframes m6-lock { 0%, 75% { font-weight: 200; opacity: .75; } 100% { font-weight: 400; opacity: 1; } }
.m6-lock { animation: m6-lock 1s both; }
.m6-sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
.m6-grid { display: grid; gap: 14px; grid-template-columns: repeat(var(--cols, 3), minmax(0, 1fr)); }
.m6-snum { flex: 0 0 30px; width: 30px; height: 30px; border-radius: 50%; display: grid; place-items: center; font-size: 14px; font-weight: 600;
  color: #F6C177; background: #13171B; border: 1px solid rgba(246,193,119,.6); position: relative; z-index: 1; }
pre.m6-code { margin: 0; padding: 14px 16px; border-radius: 14px; background: #0B0E11; border: 1px solid rgba(255,255,255,0.1);
  color: var(--m6-ink); font-size: 13px; line-height: 1.6; overflow-x: auto; }
@keyframes m6-pkt { from { left: 0; opacity: 0; } 8% { opacity: 1; } 92% { opacity: 1; } to { left: 100%; opacity: 0; } }
.m6-pkt { position: absolute; top: -4px; width: 10px; height: 10px; margin-left: -5px; border-radius: 50%; background: #F6C177;
  box-shadow: 0 0 12px #F6C177, 0 0 24px rgba(246,193,119,.5); animation: m6-pkt 4.6s linear infinite; }
@keyframes m6-hit { 0%, 80%, 100% { box-shadow: 0 0 0 0 rgba(246,193,119,0); } 88% { box-shadow: 0 0 0 6px rgba(246,193,119,.25), 0 0 18px rgba(246,193,119,.7); } }
@keyframes m6-skel { 0%, 75% { opacity: 1; } 100% { opacity: 0; visibility: hidden; } }
@keyframes m6-orb { 0%, 100% { transform: scale(.9); box-shadow: 0 0 30px rgba(246,193,119,.35); } 50% { transform: scale(1.08); box-shadow: 0 0 60px rgba(246,193,119,.7); } }
.m6-skel { position: absolute; inset: 0; z-index: 3; border-radius: 22px; background: #15191D; display: flex; flex-direction: column;
  align-items: center; justify-content: center; gap: 14px; animation: m6-skel 1.1s forwards; color: var(--m6-soft); font-size: 13px; }
.m6-orb { width: 74px; height: 74px; border-radius: 50%; background: radial-gradient(circle at 35% 30%, #FFE2B0, #F6C177 40%, #8A5A1C 100%);
  animation: m6-orb 1.2s ease-in-out infinite; }
.m6-res .m6-cnt, .m6-res .m6-lock, .m6-res .m6-lock::after, .m6-res .m6-fill { animation-delay: .85s; }
@keyframes m6-sweep { from { top: -10%; } to { top: 100%; } }
.m6-scan { position: absolute; left: 0; right: 0; height: 70px; background: linear-gradient(180deg, transparent, rgba(246,193,119,.12) 85%, rgba(246,193,119,.6));
  animation: m6-sweep 1.8s linear infinite; pointer-events: none; }
.m6-corner { position: absolute; width: 26px; height: 26px; border-color: #F6C177; border-style: solid; border-width: 0; }

/* ---------- latar animasi per halaman ---------- */
.m6-bg { position: fixed; inset: 0; z-index: 0; pointer-events: none; overflow: hidden; animation: m6-bgin .8s ease-out both; }
@keyframes m6-bgin { from { opacity: 0; } }
.m6-bg .grid-lines { position: absolute; inset: 0; background: repeating-linear-gradient(90deg, rgba(255,255,255,0.035) 0 1px, transparent 1px 120px); }
@keyframes m6-drift1 { 50% { transform: translate(-120px, 80px) scale(1.15); } }
@keyframes m6-drift2 { 50% { transform: translate(140px, -60px) scale(.9); } }
.m6-blob { position: absolute; border-radius: 50%; filter: blur(70px); }
.m6-dots { position: absolute; inset: 0; background-image: radial-gradient(rgba(255,255,255,.13) 1px, transparent 1.2px); background-size: 26px 26px; }
@keyframes m6-sweepbg { from { transform: translateY(-10%); } to { transform: translateY(110vh); } }
.m6-sweepbg { position: absolute; left: 0; right: 0; top: 0; height: 140px; background: linear-gradient(180deg, transparent, rgba(246,193,119,.08) 85%, rgba(246,193,119,.45)); animation: m6-sweepbg 5s linear infinite; }
@keyframes m6-rise { from { transform: translateY(40px); opacity: 0; } 20% { opacity: .22; } 80% { opacity: .22; } to { transform: translateY(-360px); opacity: 0; } }
.m6-word { position: absolute; bottom: 0; font-family: 'Inter Tight', sans-serif; font-weight: 300; color: rgba(233,236,239,.35); animation: m6-rise 13s linear infinite; }
@keyframes m6-eq { 0%, 100% { transform: scaleY(.25); } 50% { transform: scaleY(1); } }
.m6-col { flex: 1; background: linear-gradient(180deg, rgba(246,193,119,.22), rgba(246,193,119,0)); transform-origin: bottom; animation: m6-eq 3.2s ease-in-out infinite; border-radius: 6px 6px 0 0; }
@keyframes m6-draw { 0% { stroke-dashoffset: 600; } 45%, 70% { stroke-dashoffset: 0; } 100% { stroke-dashoffset: -600; } }
.m6-dpath { stroke-dasharray: 600; animation: m6-draw 7s ease-in-out infinite; }
@keyframes m6-pulse { 0%, 100% { opacity: .015; } 50% { opacity: .05; } }
.m6-hc { border-radius: 6px; background: #F6C177; opacity: .03; animation: m6-pulse 4s ease-in-out infinite; }

@media (max-width: 760px) {
  .m6-grid { grid-template-columns: repeat(var(--cols-sm, 1), minmax(0, 1fr)); }
  .m6-hide-sm { display: none !important; }
}
.m6-eqbar { flex: 1; min-width: 3px; border-radius: 3px; background: rgba(180,167,245,.55); transform-origin: bottom; animation: m6-eq2 1.4s ease-in-out infinite alternate; }
@keyframes m6-eq2 { from { transform: scaleY(.3); } to { transform: scaleY(1); } }
.m6-ring { position: absolute; left: 0; top: 0; width: 140px; height: 140px; margin: -70px 0 0 -70px; border-radius: 50%; border: 2px solid rgba(180,167,245,.35);
  opacity: 0; animation: m6-ring 6s ease-out infinite; }
@keyframes m6-ring { 0% { transform: scale(.3); opacity: .7; } 100% { transform: scale(5); opacity: 0; } }
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: .001s !important; animation-iteration-count: 1 !important; animation-delay: 0s !important; }
  .m6-scan, .m6-sweepbg, .m6-skel { display: none; }
}
""".replace("__FONTS__", FONTS)

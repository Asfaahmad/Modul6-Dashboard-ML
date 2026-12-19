const c = document.getElementById("c"), ctx = c.getContext("2d");
let strokes = [], current = null, timer = null;
const $ = id => document.getElementById(id);

function redraw() {
  ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, c.width, c.height);
  ctx.strokeStyle = "#111827"; ctx.lineWidth = 9; ctx.lineCap = "round"; ctx.lineJoin = "round";
  for (const s of strokes) {
    ctx.beginPath();
    s.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
    if (s.length === 1) ctx.lineTo(s[0][0] + 0.1, s[0][1]);
    ctx.stroke();
  }
}
function pos(e) {
  const r = c.getBoundingClientRect();
  return [(e.clientX - r.left) * c.width / r.width, (e.clientY - r.top) * c.height / r.height];
}
function reset() {
  $("label").textContent = "—"; $("bars").innerHTML = ""; $("ms").textContent = "";
  $("cnn2").innerHTML = "—"; $("mlp2").innerHTML = "—";
  $("mini").getContext("2d").clearRect(0, 0, 168, 168);
}
const bar = (t, cls) => `<div class="bar ${cls || ""}"><span>${t.label}</span><div class="track"><div class="fill" style="width:${(t.prob * 100).toFixed(1)}%"></div></div><span>${(t.prob * 100).toFixed(1)}%</span></div>`;

async function guess() {
  if (!strokes.length) return reset();
  const res = await fetch("/predict", { method: "POST", headers: { "Content-Type": "application/json" },
                                        body: JSON.stringify({ image: c.toDataURL("image/png") }) });
  if (!res.ok) return;
  const data = await res.json();
  const lab = $("label");
  lab.textContent = data.top[0].label; lab.classList.remove("pop"); void lab.offsetWidth; lab.classList.add("pop");
  $("bars").innerHTML = data.top.slice(0, 5).map((t, i) => bar(t, i === 0 ? "first" : "")).join("");
  $("ms").textContent = `Waktu prediksi di server: ${data.ms} ms`;
  $("cnn2").innerHTML = data.top.slice(0, 2).map((t, i) => bar(t, i === 0 ? "first" : "")).join("");
  $("mlp2").innerHTML = data.mlp.length ? data.mlp.slice(0, 2).map((t, i) => bar(t, i === 0 ? (t.label === data.top[0].label ? "first" : "miss") : "")).join("")
                                        : "File baseline MLP belum ada.";
  const m = $("mini").getContext("2d");
  data.bitmap.forEach((row, y) => row.forEach((v, x) => { m.fillStyle = `rgb(${v},${v},${v})`; m.fillRect(x * 6, y * 6, 6, 6); }));
}
c.addEventListener("pointerdown", e => { current = [pos(e)]; strokes.push(current); c.setPointerCapture(e.pointerId); redraw(); });
c.addEventListener("pointermove", e => { if (current) { current.push(pos(e)); redraw(); } });
["pointerup", "pointercancel"].forEach(ev => c.addEventListener(ev, () => {
  if (!current) return;
  current = null; clearTimeout(timer); timer = setTimeout(guess, 150);
}));
$("clear").onclick = () => { strokes = []; redraw(); reset(); };
$("undo").onclick = () => { strokes.pop(); redraw(); guess(); };
redraw();

const c = document.getElementById("c"), ctx = c.getContext("2d");
let strokes = [], current = null, timer = null;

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
  document.getElementById("label").textContent = "—";
  document.getElementById("bars").innerHTML = "";
  document.getElementById("mini").getContext("2d").clearRect(0, 0, 168, 168);
}
async function guess() {
  if (!strokes.length) return reset();
  const res = await fetch("/predict", { method: "POST", headers: { "Content-Type": "application/json" },
                                        body: JSON.stringify({ image: c.toDataURL("image/png") }) });
  if (!res.ok) return;
  const data = await res.json();
  document.getElementById("label").textContent = data.top[0].label;
  document.getElementById("bars").innerHTML = data.top.slice(0, 5).map(t =>
    `<div class="bar"><span>${t.label}</span><div class="track"><div class="fill" style="width:${(t.prob * 100).toFixed(1)}%"></div></div><span>${(t.prob * 100).toFixed(1)}%</span></div>`).join("");
  const m = document.getElementById("mini").getContext("2d");
  data.bitmap.forEach((row, y) => row.forEach((v, x) => { m.fillStyle = `rgb(${v},${v},${v})`; m.fillRect(x * 6, y * 6, 6, 6); }));
}
c.addEventListener("pointerdown", e => { current = [pos(e)]; strokes.push(current); c.setPointerCapture(e.pointerId); redraw(); });
c.addEventListener("pointermove", e => { if (current) { current.push(pos(e)); redraw(); } });
["pointerup", "pointercancel"].forEach(ev => c.addEventListener(ev, () => {
  if (!current) return;
  current = null; clearTimeout(timer); timer = setTimeout(guess, 150);
}));
document.getElementById("clear").onclick = () => { strokes = []; redraw(); reset(); };
document.getElementById("undo").onclick = () => { strokes.pop(); redraw(); guess(); };
redraw();

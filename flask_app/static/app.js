// Tebak Suara (Flask): ambil suara dari contoh / mikrofon / file, kirim ke POST /predict, tampilkan hasil.
const $ = (id) => document.getElementById(id);
const pct = (p) => (p * 100).toFixed(1).replace(".", ",") + "%";

document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("on", x === b));
  document.querySelectorAll(".tpane").forEach((p) => (p.hidden = p.id !== "t-" + b.dataset.t));
}));

function bars(list, el, good) {
  el.innerHTML = list.map((t, i) =>
    `<div class="bar ${i === 0 ? (good === false ? "miss" : "first") : ""}"><span>${t.label}</span>` +
    `<div class="track"><div class="fill" style="width:${(t.prob * 100).toFixed(1)}%"></div></div><span>${pct(t.prob)}</span></div>`).join("");
}

function drawSpec(rows) {
  const c = $("spec"), g = c.getContext("2d"), h = rows.length, w = rows[0].length;
  const img = g.createImageData(w, h);
  rows.forEach((r, y) => r.forEach((v, x) => {
    const i = (y * w + x) * 4, t = v / 255;
    img.data[i] = 11 + t * 235; img.data[i + 1] = 14 + t * 179; img.data[i + 2] = 17 + t * 102; img.data[i + 3] = 255;
  }));
  const tmp = document.createElement("canvas"); tmp.width = w; tmp.height = h;
  tmp.getContext("2d").putImageData(img, 0, 0);
  g.imageSmoothingEnabled = false; g.clearRect(0, 0, c.width, c.height); g.drawImage(tmp, 0, 0, c.width, c.height);
}

async function send(blob, name) {
  $("player").src = URL.createObjectURL(blob); $("player").hidden = false;
  $("label").textContent = "…"; $("label").classList.remove("pop");
  const fd = new FormData(); fd.append("audio", blob, name);
  const r = await fetch("/predict", { method: "POST", body: fd });
  const d = await r.json();
  if (!r.ok) { $("label").textContent = "—"; $("group").textContent = d.error; return; }
  const top = d.top[0];
  $("label").textContent = top.label; void $("label").offsetWidth; $("label").classList.add("pop");
  $("group").textContent = "Kelompok: " + d.group;
  bars(d.top, $("bars"));
  bars(d.top.slice(0, 3), $("yam2"));
  bars(d.cnn, $("cnn2"), d.cnn[0].label === top.label);
  $("ms").textContent = `YAMNet memproses ${d.seconds} detik suara dalam ${d.ms} ms`;
  $("secs").textContent = "Log-mel spectrogram (atas = frekuensi tinggi)";
  drawSpec(d.spectrogram);
}

document.querySelectorAll("[data-src]").forEach((b) => b.addEventListener("click", async () => {
  document.querySelectorAll("[data-src]").forEach((x) => x.classList.toggle("on", x === b));
  const blob = await (await fetch(b.dataset.src)).blob();
  send(blob, "contoh.wav");
}));

$("file").addEventListener("change", (e) => { const f = e.target.files[0]; if (f) send(f, f.name); });

// Rekam 5 detik lewat Web Audio, lalu ubah ke WAV 16-bit (bisa dibaca soundfile di server).
function toWav(samples, rate) {
  const buf = new ArrayBuffer(44 + samples.length * 2), v = new DataView(buf);
  const w = (o, s) => [...s].forEach((ch, i) => v.setUint8(o + i, ch.charCodeAt(0)));
  w(0, "RIFF"); v.setUint32(4, 36 + samples.length * 2, true); w(8, "WAVEfmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, rate, true);
  v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, "data"); v.setUint32(40, samples.length * 2, true);
  samples.forEach((s, i) => v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, s)) * 0x7fff, true));
  return new Blob([buf], { type: "audio/wav" });
}

$("recbtn").addEventListener("click", async () => {
  const btn = $("recbtn");
  let stream;
  try { stream = await navigator.mediaDevices.getUserMedia({ audio: true }); }
  catch { btn.textContent = "Mikrofon tidak diizinkan"; return; }
  const ctx = new AudioContext(), src = ctx.createMediaStreamSource(stream);
  const proc = ctx.createScriptProcessor(4096, 1, 1), chunks = [];
  proc.onaudioprocess = (e) => chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
  src.connect(proc); proc.connect(ctx.destination);
  let left = 5; btn.disabled = true; btn.textContent = `Merekam… ${left}`;
  const tick = setInterval(() => { left -= 1; btn.textContent = `Merekam… ${left}`; }, 1000);
  setTimeout(() => {
    clearInterval(tick); proc.disconnect(); src.disconnect(); stream.getTracks().forEach((t) => t.stop());
    const all = new Float32Array(chunks.reduce((n, c) => n + c.length, 0)); let o = 0;
    chunks.forEach((c) => { all.set(c, o); o += c.length; });
    btn.disabled = false; btn.textContent = "● Rekam lagi (5 detik)";
    send(toWav(all, ctx.sampleRate), "rekaman.wav"); ctx.close();
  }, 5000);
});

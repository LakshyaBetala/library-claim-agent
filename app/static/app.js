// Phone client. Two lanes: a 1 fps preview + mic audio to the live agent over the
// WebSocket, and full-resolution stills (2 per second) uploaded for the measurement pipeline.
// Audio helpers (resample to PCM16 @16 kHz, play PCM @24 kHz) follow the reference demo.
const $ = (s) => document.querySelector(s);
let sweepId, ws, audioCtx, micNode, stream, t0, nextPlay = 0, playing = new Set(), timers = [];
let lastAgent = null, lastUser = null;

$("#start").onclick = start;
$("#end").onclick = async () => {
  // Tell the agent so it can say goodbye, but end over HTTP too: the button must work even if the live socket dropped.
  if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: "text", text: "I have covered the whole room. Please end the sweep." }));
  await fetch(`/api/sweeps/${sweepId}/end`, { method: "POST" });
  stopCapture(); say("sys", "Sweep ended. Building the claim packet..."); pollPacket();
};

async function start() {
  $("#start").disabled = true;
  stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true },
    video: { facingMode: "environment", width: { ideal: 1920 }, height: { ideal: 1080 } },
  });
  $("#preview").srcObject = stream;
  sweepId = (await (await fetch("/api/sweeps", { method: "POST" })).json()).id;
  t0 = performance.now();
  timers.push(setInterval(sendPreview, 1000), setInterval(tick, 1000));
  startMic();
  connect();
  $("#end").disabled = false;
}

let ended = false;
function connect() {
  // The phone<->laptop tunnel drops long sockets; reconnect to the same sweep so the walk carries on.
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws/live/${sweepId}`);
  ws.onmessage = (e) => onMessage(JSON.parse(e.data));
  ws.onclose = () => { if (!ended) { say("sys", "Reconnecting..."); setTimeout(connect, 1000); } };
}

function tick() {
  const s = Math.round((performance.now() - t0) / 1000);
  $("#timer").textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

async function startMic() {
  audioCtx = audioCtx || new AudioContext();
  const src = audioCtx.createMediaStreamSource(new MediaStream(stream.getAudioTracks()));
  micNode = audioCtx.createScriptProcessor(4096, 1, 1);
  micNode.onaudioprocess = (ev) => {
    if (ws.readyState !== 1) return;
    const pcm = resample(ev.inputBuffer.getChannelData(0), audioCtx.sampleRate, 16000);
    ws.send(JSON.stringify({ type: "audio", data: b64(pcm.buffer) }));
  };
  src.connect(micNode); micNode.connect(audioCtx.destination);
}

function grab(canvas, width, quality) {
  const v = $("#preview");
  if (!v.videoWidth) return null;
  canvas.width = width; canvas.height = Math.round(width * v.videoHeight / v.videoWidth);
  canvas.getContext("2d").drawImage(v, 0, 0, canvas.width, canvas.height);
  return new Promise((res) => canvas.toBlob(res, "image/jpeg", quality));
}

async function sendPreview() {
  // One image lane: the same 1 fps frame goes to the live agent and is saved as the pipeline's still.
  const blob = await grab($("#small"), 1280, 0.75);
  const ms = Math.round(performance.now() - t0);
  if (blob && ws.readyState === 1) ws.send(JSON.stringify({ type: "video", still: true, ms, data: b64(await blob.arrayBuffer()) }));
}

let uploading = false;  // one still in flight at a time: a slow uplink otherwise queues uploads until they time out and starve the voice socket
async function uploadStill() {
  if (uploading) return;
  uploading = true;
  try {
    const v = $("#preview");
    const blob = await grab($("#big"), Math.min(1600, v.videoWidth || 1600), 0.82);
    if (!blob) return;
    const ms = Math.round(performance.now() - t0);
    const r = await fetch(`/api/sweeps/${sweepId}/frame`, { method: "POST", body: blob, headers: { "X-Sweep-Ms": String(ms), "Content-Type": "image/jpeg" } });
    if (!r.ok) return;
    showQa(await r.json());
  } catch (e) { /* dropped upload: the next tick sends a fresh frame */ }
  finally { uploading = false; }
}

function showQa(qa) {
  const box = $("#qa");
  box.textContent = qa.problem || ""; box.classList.toggle("on", !!qa.problem);
}

function onMessage(m) {
  if (m.type === "audio") return play(m.data);
  if (m.type === "stillqa") return showQa(m);
  if (m.type === "interrupted") { playing.forEach((s) => s.stop()); playing.clear(); nextPlay = 0; return; }
  if (m.type === "transcript") return transcript(m);
  if (m.type === "inventory") return inventory(m);
  if (m.type === "qa") return say("sys", m.text.replace("[capture QA] ", "Camera check: "));
  if (m.type === "progress") {
    say("sys", m.text);
    if (m.text === "packet ready") showPacket();
    return;
  }
  if (m.type === "tool") {
    if (m.name === "end_sweep") { stopCapture(); say("sys", "Sweep ended. Building the claim packet..."); pollPacket(); }
    if (m.name === "log_correction") say("sys", `Logged: ${m.args.kind} "${m.args.text}"`);
    if (m.name === "set_locale") $("#locale").textContent = `${m.result.country} / ${m.result.currency}`;
    return;
  }
  if (m.type === "error") say("sys", "Error: " + m.message);
}

function transcript(m) {
  const cls = m.who === "agent" ? "agent" : "user";
  let el = m.who === "agent" ? lastAgent : lastUser;
  if (!el) { el = document.createElement("p"); el.className = cls; $("#talk").append(el); }
  el.textContent = (m.who === "agent" ? "Agent: " : "You: ") + m.text;
  if (m.who === "agent") lastAgent = m.final ? null : el; else lastUser = m.final ? null : el;
  $("#talk").scrollTop = 1e9;
}

function say(cls, text) { const p = document.createElement("p"); p.className = cls; p.textContent = text; $("#talk").append(p); }

function inventory(m) {
  $("#counts").textContent = `${m.spines_read} spines read · ${m.identified} identified · markers ${m.markers_seen.join(", ") || "none yet"} · ${m.frames_saved} frames`;
  $("#lines").innerHTML = "";
  for (const l of m.lines) {
    const li = document.createElement("li");
    li.className = l.status;
    li.innerHTML = `${esc(l.title || l.spine)} <small>${esc(l.author || "")} ${l.price ? "· " + esc(l.price) : ""} · ${esc(l.status)}</small>`;
    $("#lines").append(li);
  }
}

function stopCapture() { ended = true; timers.forEach(clearInterval); timers = []; $("#end").disabled = true; $("#qa").classList.remove("on"); }

async function pollPacket() {
  for (let i = 0; i < 120; i++) {
    const s = await (await fetch(`/api/sweeps/${sweepId}`)).json();
    if (s.packet_ready) return showPacket();
    await new Promise((r) => setTimeout(r, 5000));
  }
}

function showPacket() {
  $("#packet").innerHTML = `<a href="/sweeps/${sweepId}/report.html" target="_blank">Open report</a> · <a href="/sweeps/${sweepId}/claim_packet.json" target="_blank">claim_packet.json</a>`;
}

function play(data) {
  audioCtx = audioCtx || new AudioContext();
  const bytes = Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
  const pcm = new Int16Array(bytes.buffer);
  const buf = audioCtx.createBuffer(1, pcm.length, 24000);
  const ch = buf.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 32768;
  const s = audioCtx.createBufferSource();
  s.buffer = buf; s.connect(audioCtx.destination);
  const at = Math.max(audioCtx.currentTime, nextPlay);
  s.start(at); nextPlay = at + buf.duration;
  playing.add(s); s.onended = () => playing.delete(s);
}

function resample(input, inRate, outRate) {
  const ratio = inRate / outRate, n = Math.floor(input.length / ratio), out = new Int16Array(n);
  for (let i = 0; i < n; i++) {
    const x = i * ratio, a = Math.floor(x), b = Math.min(a + 1, input.length - 1), w = x - a;
    const v = Math.max(-1, Math.min(1, input[a] * (1 - w) + input[b] * w));
    out[i] = v < 0 ? v * 0x8000 : v * 0x7fff;
  }
  return out;
}

function b64(buf) { let s = ""; const b = new Uint8Array(buf); for (let i = 0; i < b.length; i++) s += String.fromCharCode(b[i]); return btoa(s); }
function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]); }

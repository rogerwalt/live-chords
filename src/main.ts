import "./style.css";
import { DEFAULT_CONFIG, type AnalysisResult, type Candidate, type EngineConfig, type TimelineSegment } from "./engine/live";
import type { FromWorker, ToWorker } from "./engine/protocol";
import type { TuningState } from "./dsp/tuning";
import type { DictionaryName } from "./model/vocab";
import type { KeyState } from "./model/key";
import { romanNumeral, type KeyRef } from "./model/roman";
import { drawSignalChart } from "./ui/chart";
import type { LevelSeries } from "./engine/live";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const ui = {
  start: $<HTMLButtonElement>("start"),
  clear: $<HTMLButtonElement>("clear"),
  status: $("status"),
  level: $("level"),
  chordCard: document.querySelector(".chord-card") as HTMLElement,
  chord: $("chord"),
  harte: $("harte"),
  roman: $("roman"),
  confBar: $("conf-bar"),
  confText: $("conf-text"),
  alternatives: $("alternatives"),
  sureNote: $("sure-note"),
  candidates: $("candidates"),
  a4: $("a4"),
  cents: $("cents"),
  needle: $("needle"),
  tuneConf: $("tune-conf"),
  timeline: $("timeline"),
  chart: $<HTMLCanvasElement>("chart"),
  meter: document.querySelector(".meter") as HTMLElement,
  meterMin: $("meter-min"),
  minLevel: $<HTMLInputElement>("cfg-min"),
  minLevelVal: $("cfg-min-val"),
  history: $("history"),
  stats: $("stats"),
  key: $("key"),
  keyBar: $("key-bar"),
  keyText: $("key-text"),
  keyAlt: $("key-alt"),
  models: $<HTMLSelectElement>("cfg-models"),
  dict: $<HTMLSelectElement>("cfg-dict"),
  unsure: $<HTMLInputElement>("cfg-unsure"),
  unsureVal: $("cfg-unsure-val"),
  window: $<HTMLInputElement>("cfg-window"),
  windowVal: $("cfg-window-val"),
};

const worker = new Worker(new URL("./engine/worker.ts", import.meta.url), { type: "module" });
const send = (m: ToWorker, transfer: Transferable[] = []) => worker.postMessage(m, transfer);

let config: EngineConfig = { ...DEFAULT_CONFIG };
let threads = 1;
let currentKey: (KeyRef & { name: string }) | null = null; // numerals are relative to this
/** Roman numeral of a Harte label in the currently detected key ("" if no key yet / no chord). */
const rn = (harte: string) => (currentKey ? romanNumeral(harte, currentKey) : "");
let gen = 0; // bumped by "Clear"; results from before a clear are dropped
let audio: { ctx: AudioContext; stream: MediaStream; analyser: AnalyserNode } | null = null;

// ---------- worker messages ----------
worker.onmessage = (e: MessageEvent<FromWorker>) => {
  const m = e.data;
  switch (m.type) {
    case "status":
      ui.status.textContent = m.text;
      break;
    case "ready":
      threads = m.threads;
      ui.start.disabled = false;
      ui.status.textContent = `Ready (models loaded in ${(m.loadMs / 1000).toFixed(1)} s)`;
      break;
    case "tuning":
      if (m.gen === gen) renderTuning(m.tuning);
      break;
    case "result":
      if (m.gen === gen) renderResult(m.result);
      break;
    case "error":
      ui.status.textContent = "Error: " + m.message;
      console.error(m.message);
      break;
  }
};
worker.onerror = (e) => (ui.status.textContent = "Worker error: " + e.message);
// One source of truth: the controls always start at the engine defaults (the browser must not
// restore old form values, or the controls and the running analysis would disagree).
function syncControls() {
  ui.models.value = String(config.models);
  ui.dict.value = config.dictionary;
  ui.unsure.value = String(Math.round(config.uncertainBelow * 100));
  ui.unsureVal.textContent = `${ui.unsure.value}%`;
  ui.window.value = String(config.windowSec);
  ui.windowVal.textContent = `${config.windowSec} s`;
  ui.minLevel.value = String(config.minLevelDb);
  showMinLevel();
}
const fmtDb = (db: number) => `${db < 0 ? "−" : ""}${Math.abs(Math.round(db))} dBFS`;
function showMinLevel() {
  ui.minLevelVal.textContent = fmtDb(config.minLevelDb);
  ui.meterMin.style.left = `${Math.max(0, Math.min(100, ((config.minLevelDb + 60) / 60) * 100))}%`;
}
syncControls();
send({ type: "init", config });
queueMicrotask(clearAll); // draw the empty, fixed-size layout

// ---------- microphone ----------
async function startMic() {
  ui.start.disabled = true;
  clearAll(); // every run starts from a clean slate (and drops late results of the last one)
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      // raw signal: speech processing would damage music
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
    });
    const ctx = new AudioContext({ latencyHint: "interactive" });
    await ctx.audioWorklet.addModule(new URL("capture-worklet.js", document.baseURI).href);
    const src = ctx.createMediaStreamSource(stream);
    const node = new AudioWorkletNode(ctx, "capture", { numberOfInputs: 1, numberOfOutputs: 1 });
    const mute = ctx.createGain();
    mute.gain.value = 0; // keep the graph pulled without playing the mic back
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 1024;
    src.connect(node).connect(mute).connect(ctx.destination);
    src.connect(analyser);
    const ch = new MessageChannel();
    node.port.postMessage({ port: ch.port1 }, [ch.port1]);
    send({ type: "start", inputRate: ctx.sampleRate, audio: ch.port2 }, [ch.port2]);
    audio = { ctx, stream, analyser };
    ui.start.textContent = "Stop";
    ui.start.classList.add("stop");
    ui.status.textContent = `Listening at ${ctx.sampleRate} Hz…`;
    requestAnimationFrame(meterLoop);
  } catch (err) {
    ui.status.textContent = "Microphone unavailable: " + (err instanceof Error ? err.message : String(err));
  } finally {
    ui.start.disabled = false;
  }
}

function stopMic() {
  send({ type: "stop" });
  if (audio) {
    audio.stream.getTracks().forEach((t) => t.stop());
    void audio.ctx.close();
    audio = null;
  }
  ui.start.textContent = "Start microphone";
  ui.start.classList.remove("stop");
  ui.status.textContent = "Stopped";
  ui.level.style.width = "0";
}

ui.start.onclick = () => (audio ? stopMic() : startMic());

/** Reset everything shown (chord, candidates, tuning, timeline, stats) and the analysis state behind it. */
function clearAll() {
  gen++;
  send({ type: "reset", gen });
  ui.chord.textContent = "–";
  ui.harte.innerHTML = "&nbsp;";
  ui.roman.innerHTML = "&nbsp;";
  ui.confBar.style.width = "0";
  ui.confText.textContent = "–";
  ui.chordCard.classList.remove("unsure");
  ui.alternatives.classList.remove("show");
  ui.sureNote.hidden = false;
  ui.sureNote.textContent = audio ? "Listening…" : "Press Start microphone to begin";
  renderCandidates([], "");
  renderTuning({ cents: 0, a4: 440, confidence: 0, peaks: 0, appliedCents: 0 });
  ui.tuneConf.textContent = "Starting at 440 Hz";
  renderKey({ key: null, candidates: [] });
  ui.chordCard.classList.remove("quiet");
  ui.timeline.replaceChildren();
  ui.history.replaceChildren();
  lastSeries = null;
  drawChart();
  renderStats(null);
}
ui.clear.onclick = clearAll;

const meterBuf = new Float32Array(1024);
function meterLoop() {
  if (!audio) return;
  audio.analyser.getFloatTimeDomainData(meterBuf);
  let s = 0;
  for (const v of meterBuf) s += v * v;
  const db = 10 * Math.log10(s / meterBuf.length + 1e-12);
  ui.level.style.width = `${Math.max(0, Math.min(100, ((db + 60) / 60) * 100))}%`;
  ui.meter.classList.toggle("low", db < config.minLevelDb);
  requestAnimationFrame(meterLoop);
}

// ---------- rendering ----------
const pct = (p: number) => `${Math.round(100 * p)}%`;

let lastSeries: LevelSeries | null = null;
function drawChart() {
  drawSignalChart(ui.chart, lastSeries, { minLevelDb: config.minLevelDb, uncertainBelow: config.uncertainBelow });
}
window.addEventListener("resize", drawChart);

function renderResult(r: AnalysisResult) {
  renderKey(r.key); // first: every numeral below is relative to it
  renderTuning(r.tuning);
  renderTimeline(r.timeline, r.chordTime);
  renderHistory(r.timeline);
  renderStats(r);
  lastSeries = r.series;
  drawChart();
  ui.chordCard.classList.toggle("quiet", r.lowSignal);
  if (r.lowSignal) {
    ui.chord.textContent = "—";
    ui.roman.textContent = "Too little signal";
    ui.harte.textContent = `${fmtDb(r.levelDb)}, needs at least ${fmtDb(config.minLevelDb)}`;
    ui.confBar.style.width = "0";
    ui.confText.textContent = "not analysed";
    ui.chordCard.classList.remove("unsure");
    ui.alternatives.classList.remove("show");
    ui.sureNote.hidden = false;
    ui.sureNote.textContent = "Nothing is analysed below the minimum signal: play louder or move closer to the microphone";
    return;
  }
  ui.chord.textContent = r.chord.pretty;
  ui.harte.textContent = r.chord.name;
  const numeral = rn(r.chord.name);
  ui.roman.textContent = numeral ? `${numeral} in ${currentKey!.name}` : "\u00a0";
  ui.confBar.style.width = `${(100 * r.chord.p).toFixed(1)}%`;
  ui.confText.textContent = `${pct(r.chord.p)} ${r.uncertain ? "unsure" : "sure"}`;
  ui.chordCard.classList.toggle("unsure", r.uncertain);
  ui.alternatives.classList.toggle("show", r.uncertain);
  ui.sureNote.hidden = r.uncertain;
  ui.sureNote.textContent = `Sure: other candidates are listed when certainty drops below ${pct(config.uncertainBelow)}`;
  if (r.uncertain) renderCandidates(r.candidates, r.chord.name);
}

/** Always exactly `config.candidates` rows (blank when fewer), so the chord card keeps its size. */
function renderCandidates(cands: AnalysisResult["candidates"], current: string) {
  const rows: HTMLLIElement[] = [];
  for (let i = 0; i < config.candidates; i++) {
    const c = cands[i];
    const li = document.createElement("li");
    li.innerHTML = `<span class="name"></span><div class="bar"><div></div></div><span class="p num"></span>`;
    if (c) {
      if (c.name === current) li.className = "current";
      const name = li.querySelector(".name")!;
      name.textContent = c.pretty;
      const small = document.createElement("small");
      small.textContent = [rn(c.name), c.name].filter(Boolean).join(" · ");
      name.append(small);
      (li.querySelector(".bar > div") as HTMLElement).style.width = `${(100 * c.p).toFixed(1)}%`;
      li.querySelector(".p")!.textContent = pct(c.p);
    } else {
      li.style.visibility = "hidden";
    }
    rows.push(li);
  }
  ui.candidates.replaceChildren(...rows);
}

function renderStats(r: AnalysisResult | null) {
  const rows: [string, string][] = [
    ["Models", r ? String(r.models) : "–"],
    ["Update time", r ? (r.lowSignal ? "– (not analysed)" : `${r.inferenceMs.toFixed(0)} ms`) : "–"],
    ["Signal", r ? fmtDb(r.levelDb) : "–"],
    ["Window", r ? `${((r.windowFrames * 512) / 22050).toFixed(1)} s` : "–"],
    ["Behind live", r ? `${(r.audioTime - r.chordTime).toFixed(2)} s` : "–"],
    ["Tuning applied", r ? `${r.tuning.appliedCents >= 0 ? "+" : "−"}${Math.abs(r.tuning.appliedCents).toFixed(1)} ¢` : "–"],
    ["Threads", `${threads}${threads === 1 ? " (not isolated)" : ""}`],
  ];
  ui.stats.replaceChildren(
    ...rows.flatMap(([k, v]) => {
      const dt = document.createElement("dt");
      dt.textContent = k;
      const dd = document.createElement("dd");
      dd.textContent = v;
      return [dt, dd];
    }),
  );
}

function renderKey(k: KeyState) {
  currentKey = k.key ? { tonic: k.key.tonic, mode: k.key.mode, name: k.key.name } : null;
  if (!k.key) {
    ui.key.textContent = "–";
    ui.keyBar.style.width = "0";
    ui.keyText.textContent = "–";
    ui.keyAlt.textContent = "Waiting for chords…";
    return;
  }
  ui.key.textContent = k.key.name;
  ui.keyBar.style.width = `${(100 * k.key.p).toFixed(1)}%`;
  ui.keyText.textContent = `${pct(k.key.p)} certain`;
  const alt = k.candidates.slice(1).map((c) => `${c.name} ${pct(c.p)}`).join(" · ");
  ui.keyAlt.textContent = alt ? `Next: ${alt}` : "\u00a0";
}

const fmtTime = (t: number) => `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, "0")}`;
const rootHue = (name: string) => {
  const pc = PC[name.split(":")[0]];
  return pc === undefined ? null : `hsl(${pc * 30} 60% 66%)`;
};

/** Chord list, newest first. Blips shorter than 0.3 s are dropped and neighbours merged. */
/**
 * Absorb blips shorter than `minDur` into the preceding chord (the still-growing last segment
 * is kept), then merge equal neighbours. Used by both the timeline and the list.
 */
function smoothSegments(segs: TimelineSegment[], minDur = 0.3): TimelineSegment[] {
  const out: TimelineSegment[] = [];
  let carryStart: number | null = null;
  segs.forEach((s, i) => {
    const prev = out[out.length - 1];
    if (s.end - s.start < minDur && i < segs.length - 1) {
      if (prev) {
        prev.end = s.end;
        // an absorbed blip is a runner-up of the chord it was folded into
        if (!s.quiet && !prev.quiet) prev.alternatives = mergeAlternatives(prev.name, prev.alternatives, [{ name: s.name, pretty: s.pretty, p: s.pMax }]);
      } else carryStart ??= s.start;
      return;
    }
    const seg = { ...s, start: carryStart ?? s.start };
    carryStart = null;
    if (prev && prev.name === seg.name && prev.quiet === seg.quiet) {
      const n0 = prev.end - prev.start, n1 = seg.end - seg.start;
      prev.pMean = (prev.pMean * n0 + seg.pMean * n1) / (n0 + n1);
      prev.pMax = Math.max(prev.pMax, seg.pMax);
      prev.alternatives = mergeAlternatives(prev.name, prev.alternatives, seg.alternatives);
      prev.end = seg.end;
    } else out.push(seg);
  });
  return out;
}

/** Union of runner-up lists (highest p per chord), without the segment's own chord, top 2. */
function mergeAlternatives(own: string, a: Candidate[], b: Candidate[]): Candidate[] {
  const best = new Map<string, Candidate>();
  for (const c of [...a, ...b]) {
    if (c.name === own) continue;
    const cur = best.get(c.name);
    if (!cur || c.p > cur.p) best.set(c.name, c);
  }
  return [...best.values()].sort((x, y) => y.p - x.p).slice(0, 2);
}

function renderHistory(segs: TimelineSegment[]) {
  const list = smoothSegments(segs);
  ui.history.replaceChildren(
    ...list.reverse().map((s, i) => {
      const tr = document.createElement("tr");
      tr.className = [i === 0 ? "live" : "", s.quiet ? "quiet" : ""].join(" ").trim();
      const alts = s.alternatives.map((a) => `${a.pretty}${rn(a.name) ? ` (${rn(a.name)})` : ""} ${pct(a.p)}`).join(" · ");
      const cells = [fmtTime(s.start), s.pretty, rn(s.name), s.name, `${(s.end - s.start).toFixed(1)} s${i === 0 ? " …" : ""}`,
        s.quiet ? "" : pct(s.pMax), s.quiet ? "" : alts];
      for (const [j, text] of cells.entries()) {
        const td = document.createElement("td");
        if (j === 1) {
          const sw = document.createElement("span");
          sw.className = "swatch";
          sw.style.background = rootHue(s.name) ?? "#2b2f37";
          td.append(sw);
        }
        if (j === 6) td.className = "alts";
        if (j === 5 && !s.quiet) {
          td.className = "cert" + (s.pMax < config.uncertainBelow ? " unsure" : "");
          td.title = `max ${pct(s.pMax)}, mean ${pct(s.pMean)} over the segment`;
          const bar = document.createElement("span");
          bar.className = "mini-bar";
          bar.innerHTML = "<span></span>";
          (bar.firstChild as HTMLElement).style.width = `${(100 * s.pMax).toFixed(0)}%`;
          td.append(bar);
        }
        td.append(text);
        tr.append(td);
      }
      return tr;
    }),
  );
}

function renderTuning(t: TuningState & { appliedCents: number }) {
  const sign = t.cents >= 0.05 ? "+" : t.cents <= -0.05 ? "−" : "±";
  ui.a4.textContent = `A4 = ${t.a4.toFixed(1)} Hz`;
  ui.cents.textContent = `${sign}${Math.abs(t.cents).toFixed(1)} ¢ from 440 Hz`;
  ui.needle.style.left = `${50 + t.cents}%`;
  ui.tuneConf.textContent =
    t.confidence < 0.1 ? "Listening… (assuming 440 Hz until there is enough evidence)" :
    t.confidence < 0.4 ? `Settling (certainty ${pct(t.confidence)})` :
    `Stable (certainty ${pct(t.confidence)})`;
}

const WINDOW = 30;
const PC: Record<string, number> = { C: 0, "C#": 1, D: 2, Eb: 3, E: 4, F: 5, "F#": 6, G: 7, Ab: 8, A: 9, Bb: 10, B: 11 };
function renderTimeline(segs: TimelineSegment[], now: number) {
  const t0 = now - WINDOW;
  const px = ui.timeline.clientWidth / WINDOW; // pixels per second
  const shown = smoothSegments(segs).filter((s) => s.end > t0);
  ui.timeline.replaceChildren(
    ...shown.map((s, i) => {
      const el = document.createElement("div");
      const a = Math.max(s.start, t0);
      const pc = PC[s.name.split(":")[0]];
      el.className = "seg" + (s.quiet ? " quiet" : pc === undefined ? " nc" : "") + (i === shown.length - 1 ? " live" : "");
      el.style.left = `${((a - t0) / WINDOW) * 100}%`;
      el.style.width = `calc(${((s.end - a) / WINDOW) * 100}% - 2px)`;
      if (pc !== undefined) el.style.setProperty("--h", String(pc * 30));
      const numeral = rn(s.name);
      el.title = s.quiet ? `Too quiet, not analysed, ${(s.end - s.start).toFixed(1)} s` :
        `${s.pretty}${numeral ? ` = ${numeral} in ${currentKey!.name}` : ""} (${s.name}), ${(s.end - s.start).toFixed(1)} s, ` +
        `max ${pct(s.pMax)}` + (s.alternatives.length ? `; runner-ups ${s.alternatives.map((a) => `${a.pretty} ${pct(a.p)}`).join(", ")}` : "");
      if ((s.end - a) * px >= 34) {
        // label only where it fits; narrow segments keep the tooltip
        const c = document.createElement("span");
        c.className = "c";
        c.textContent = s.quiet ? "quiet" : s.pretty;
        el.append(c);
        if (numeral) {
          const r = document.createElement("span");
          r.className = "r";
          r.textContent = numeral;
          el.append(r);
        }
      }
      return el;
    }),
  );
}

// ---------- settings ----------
function updateConfig(c: Partial<EngineConfig>) {
  config = { ...config, ...c };
  send({ type: "config", config: c });
}
ui.models.onchange = () => updateConfig({ models: Number(ui.models.value) });
ui.dict.onchange = () => updateConfig({ dictionary: ui.dict.value as DictionaryName });
ui.unsure.oninput = () => {
  ui.unsureVal.textContent = `${ui.unsure.value}%`;
  updateConfig({ uncertainBelow: Number(ui.unsure.value) / 100 });
  drawChart();
};
ui.minLevel.oninput = () => {
  updateConfig({ minLevelDb: Number(ui.minLevel.value) });
  showMinLevel();
  drawChart();
};
ui.window.oninput = () => {
  ui.windowVal.textContent = `${ui.window.value} s`;
  updateConfig({ windowSec: Number(ui.window.value) });
};

/// <reference lib="webworker" />
/**
 * Analysis worker: owns the ONNX sessions and the LiveEngine. Audio arrives directly from the
 * AudioWorklet over a MessagePort; results are posted to the main thread.
 */
import * as ort from "onnxruntime-web/wasm";
import { ChordNetEnsemble, type OrtLike } from "../model/ensemble";
import type { VocabFile } from "../model/vocab";
import { DEFAULT_CONFIG, LiveEngine, type EngineConfig } from "./live";
import type { FromWorker, ToWorker } from "./protocol";

declare const self: DedicatedWorkerGlobalScope;

const BASE = new URL(import.meta.env.BASE_URL, self.location.origin).href;
const post = (m: FromWorker) => self.postMessage(m);

let ensemble: ChordNetEnsemble | null = null;
let vocab: VocabFile | null = null;
let config: EngineConfig = DEFAULT_CONFIG;
let engine: LiveEngine | null = null;
let audioPort: MessagePort | null = null;
let session = 0; // bumps on every start/stop/reset so a stale loop exits
let gen = 0; // UI generation, set by "reset"; stamped on every result
let inputRate = 48000;

async function init(cfg: EngineConfig) {
  config = cfg;
  const t0 = performance.now();
  const threads = self.crossOriginIsolated ? Math.max(1, Math.min(4, navigator.hardwareConcurrency || 1)) : 1;
  ort.env.wasm.wasmPaths = BASE + "ort/";
  ort.env.wasm.numThreads = threads;
  post({ type: "status", text: "Loading chord models…" });
  const fetchBytes = async (p: string) => {
    const r = await fetch(BASE + p);
    if (!r.ok) throw new Error(`${p}: HTTP ${r.status} (run: uv run tools/export_models.py)`);
    return new Uint8Array(await r.arrayBuffer());
  };
  const [models, vocabJson] = await Promise.all([
    Promise.all([0, 1, 2, 3, 4].map((i) => fetchBytes(`models/chordnet_s${i}.onnx`))),
    fetchBytes("models/vocab.json"),
  ]);
  vocab = JSON.parse(new TextDecoder().decode(vocabJson));
  ensemble = await ChordNetEnsemble.create(ort as unknown as OrtLike, models, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  post({ type: "ready", threads, loadMs: performance.now() - t0 });
}

function start(rate: number, port: MessagePort) {
  stop();
  attach(rate, port);
}

/** Fresh engine (tuning back to 440 Hz, empty history) reading from the given audio port. */
function attach(rate: number, port: MessagePort) {
  engine = new LiveEngine(ensemble!, vocab!, rate, config);
  inputRate = rate;
  audioPort = port;
  const eng = engine;
  let lastTuningPost = 0;
  port.onmessage = (e: MessageEvent<Float32Array>) => {
    eng.pushAudio(e.data);
    // tuning updates even before the first chord result (and between slow inferences)
    const now = performance.now();
    if (now - lastTuningPost > 200) {
      lastTuningPost = now;
      post({ type: "tuning", gen, tuning: eng.tuningState, audioTime: eng.audioTime });
    }
  };
  void loop(++session, eng);
}

function reset(g: number) {
  gen = g;
  if (audioPort) attach(inputRate, audioPort); // keep listening, start from scratch
}

function stop() {
  session++;
  audioPort?.close();
  audioPort = null;
  engine = null;
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

async function loop(id: number, eng: LiveEngine) {
  while (id === session) {
    if (!eng.hasNewFrames) {
      await sleep(10);
      continue;
    }
    const t0 = performance.now();
    const result = await eng.analyse();
    if (id !== session) return;
    if (result) post({ type: "result", gen, result });
    // let queued audio messages through; cap at ~10 updates/s
    await sleep(Math.max(0, 100 - (performance.now() - t0)));
  }
}

self.onmessage = async (e: MessageEvent<ToWorker>) => {
  const m = e.data;
  try {
    switch (m.type) {
      case "init":
        await init(m.config);
        break;
      case "start":
        start(m.inputRate, m.audio);
        break;
      case "stop":
        stop();
        break;
      case "reset":
        reset(m.gen);
        break;
      case "config":
        config = { ...config, ...m.config };
        engine?.setConfig(m.config);
        break;
    }
  } catch (err) {
    post({ type: "error", message: err instanceof Error ? err.message : String(err) });
  }
};

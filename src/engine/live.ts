/**
 * Live chord recognition: microphone samples in, chord estimate + tuning out.
 *
 *   mic (44.1/48 kHz) -> resample to 22.05 kHz -> level per frame (signal gate)
 *                                              -> tuning estimator
 *                                              -> streaming CQT (tuned) -> frame history
 *   analyse(): last `windowSec` of CQT frames -> ChordNet ensemble -> HMM decode
 *
 * ChordNet is not causal (instance norm over the whole input + bidirectional LSTM), so each
 * analysis re-runs the model on a sliding window and reports the chord a few frames before
 * the newest one, where the network already has some right-hand context.
 *
 * Below `minLevelDb` nothing is analysed: the model is not run and those frames are recorded
 * as "too quiet" instead of as a chord.
 */
import { HOP, N_OUT, SR, StreamingCQT } from "../dsp/cqt";
import { StreamingResampler } from "../dsp/stream";
import { TuningEstimator, type TuningState } from "../dsp/tuning";
import { ChordDecoder } from "../model/decoder";
import type { ChordNetEnsemble } from "../model/ensemble";
import { KeyEstimator, type KeyState } from "../model/key";
import { chordTones, prettyChord, type DictionaryName, type VocabFile } from "../model/vocab";

export interface EngineConfig {
  dictionary: DictionaryName;
  /** ensemble members to average, 1..5 */
  models: number;
  /** model input length in seconds */
  windowSec: number;
  /** report the chord this many frames before the newest analysed frame */
  reportLagFrames: number;
  /** below this confidence, alternatives are listed */
  uncertainBelow: number;
  /** number of alternatives to list */
  candidates: number;
  /** signal gate: below this level (dBFS, RMS) nothing is analysed */
  minLevelDb: number;
}

export const DEFAULT_CONFIG: EngineConfig = {
  dictionary: "submission",
  models: 5, // full ensemble, as lv-chordia
  windowSec: 4, // accuracy close to longer windows; 1 s is the most responsive/cheapest
  reportLagFrames: 6,
  uncertainBelow: 0.7,
  candidates: 5,
  minLevelDb: -50,
};

export interface Candidate {
  name: string; // Harte label, e.g. "A:min7"
  pretty: string; // "Am7"
  p: number; // probability (0..1)
}

export interface TimelineSegment {
  start: number; // seconds since start
  end: number;
  /** Harte label; "" for a stretch that was too quiet to analyse */
  name: string;
  pretty: string;
  quiet: boolean;
  /** highest per-frame probability of this chord within the segment (0..1) */
  pMax: number;
  /** mean per-frame probability over the segment (0..1) */
  pMean: number;
  /** runner-up chords during the segment, by their highest per-frame probability */
  alternatives: Candidate[];
}

export interface LevelSeries {
  /** time (s) of the last point; points are spaced `step` seconds apart */
  end: number;
  step: number;
  /** smoothed RMS level in dBFS */
  levelDb: number[];
  /** probability of the decoded chord per point (NaN where too quiet / not analysed) */
  certainty: number[];
}

export interface AnalysisResult {
  /** too little signal at the reported time: nothing was analysed, `chord` is a placeholder */
  lowSignal: boolean;
  /** smoothed level at the reported time, dBFS */
  levelDb: number;
  chord: Candidate;
  uncertain: boolean;
  /** top alternatives (including the detected chord) by posterior, only when uncertain */
  candidates: Candidate[];
  tuning: TuningState & { appliedCents: number };
  /** seconds of audio received so far */
  audioTime: number;
  /** time (seconds since start) the reported chord refers to */
  chordTime: number;
  inferenceMs: number;
  models: number;
  windowFrames: number;
  /** chord history since start/clear (oldest first; the last one is still growing) */
  timeline: TimelineSegment[];
  /** last 30 s of signal level and chord certainty, ending at `chordTime` */
  series: LevelSeries;
  key: KeyState;
}

const FRAME_SEC = HOP / SR;
const QUIET = -1; // chord index used for "too quiet" frames
const ALTERNATIVES = 2;
const SERIES_SEC = 30;
const SERIES_DECIMATE = 2; // one plotted point per 2 frames (~46 ms)

interface Segment {
  start: number; // absolute frames
  end: number;
  chord: number; // vocabulary index, or QUIET
  pMax: number;
  pSum: number;
  /** per-chord max posterior while the segment is open; replaced by `alts` when it closes */
  maxPost?: Float32Array;
  alts?: { chord: number; p: number }[];
}

export class LiveEngine {
  private resampler: StreamingResampler;
  private readonly tuning = new TuningEstimator(SR);
  private readonly cqt = new StreamingCQT(0);
  private frames: Float32Array[] = [];
  private framesBase = 0; // absolute index of frames[0]
  private samples22k = 0;
  private lastTuningApply = 0;
  private decoder!: ChordDecoder;
  private names!: string[];
  private prettyNames!: string[];
  private lastAnalysedFrame = -1;
  private committedUpTo = -1; // last absolute frame committed to the timeline
  private timeline: Segment[] = [];
  private tones!: number[][];
  private roots!: number[];
  private basses!: number[];
  private readonly key = new KeyEstimator();
  // per-frame history (absolute frame index - histBase): mean square level, decoded-chord certainty
  private histBase = 0;
  private power: number[] = [];
  private certainty: number[] = [];
  private blockAcc = 0;
  private blockLen = 0;
  config: EngineConfig;

  constructor(
    private readonly ensemble: ChordNetEnsemble,
    private readonly vocab: VocabFile,
    inputRate: number,
    config: Partial<EngineConfig> = {},
  ) {
    this.resampler = new StreamingResampler(inputRate, SR);
    this.config = { ...DEFAULT_CONFIG, ...config };
    this.tuning.minLevelDb = this.config.minLevelDb;
    this.setDictionary(this.config.dictionary);
  }

  setConfig(c: Partial<EngineConfig>): void {
    const dictChanged = c.dictionary && c.dictionary !== this.config.dictionary;
    this.config = { ...this.config, ...c };
    this.tuning.minLevelDb = this.config.minLevelDb;
    if (dictChanged) this.setDictionary(this.config.dictionary);
  }

  private setDictionary(d: DictionaryName): void {
    const chords = this.vocab.dicts[d];
    this.decoder = new ChordDecoder(chords);
    this.names = chords.map((c) => c.name);
    this.prettyNames = chords.map((c) => prettyChord(c, this.vocab.noteNames));
    this.tones = chords.map((c) => chordTones(c));
    this.roots = chords.map((c) => c.root);
    this.basses = chords.map((c) => c.bass);
    this.timeline = []; // indices refer to the old vocabulary
  }

  /** Feed raw microphone samples (mono, at the input rate). */
  pushAudio(chunk: Float32Array): void {
    const x = this.resampler.process(chunk);
    if (x.length === 0) return;
    this.samples22k += x.length;
    // level per CQT hop: block i = samples [i*HOP, (i+1)*HOP) ~ frame i
    for (let i = 0; i < x.length; i++) {
      this.blockAcc += x[i] * x[i];
      if (++this.blockLen === HOP) {
        this.power.push(this.blockAcc / HOP);
        this.certainty.push(NaN);
        this.blockAcc = 0;
        this.blockLen = 0;
      }
    }
    const keepHist = Math.ceil(60 / FRAME_SEC);
    if (this.power.length > keepHist + 512) {
      const drop = this.power.length - keepHist;
      this.power.splice(0, drop);
      this.certainty.splice(0, drop);
      this.histBase += drop;
    }
    this.tuning.push(x);
    this.maybeRetune();
    for (const fr of this.cqt.push(x)) this.frames.push(fr);
    const keep = Math.ceil(30 / FRAME_SEC);
    if (this.frames.length > keep + 256) {
      const drop = this.frames.length - keep;
      this.frames.splice(0, drop);
      this.framesBase += drop;
    }
  }

  /** Smoothed level (dBFS) around absolute frame f (+-5 frames, ~0.23 s). */
  levelDb(f: number): number {
    let s = 0, n = 0;
    for (let i = f - 5; i <= f + 5; i++) {
      const k = i - this.histBase;
      if (k >= 0 && k < this.power.length) { s += this.power[k]; n++; }
    }
    return 10 * Math.log10((n ? s / n : 0) + 1e-12);
  }

  /** Move the CQT reference to the running tuning estimate when it has drifted. */
  private maybeRetune(): void {
    const est = this.tuning.state.cents;
    const applied = this.cqt.tuningCents;
    // stay continuous across the +-50 cent wrap: a jump of a semitone would transpose chords
    const target = est + 100 * Math.round((applied - est) / 100);
    if (Math.abs(target - applied) >= 1.5 && this.samples22k - this.lastTuningApply >= SR) {
      this.cqt.setTuning(target);
      this.lastTuningApply = this.samples22k;
    }
  }

  get hasNewFrames(): boolean {
    return this.framesBase + this.frames.length - 1 > this.lastAnalysedFrame;
  }

  get tuningState(): TuningState & { appliedCents: number } {
    return { ...this.tuning.state, appliedCents: this.cqt.tuningCents };
  }

  /** seconds of audio received */
  get audioTime(): number {
    return this.samples22k / SR;
  }

  /** Run the model on the latest window; null until ~1 s of frames exist. */
  async analyse(): Promise<AnalysisResult | null> {
    const cfg = this.config;
    const avail = this.frames.length;
    const T = Math.min(avail, Math.round(cfg.windowSec / FRAME_SEC));
    if (T < Math.round(1 / FRAME_SEC)) return null;
    const first = avail - T;
    const absFirst = this.framesBase + first;
    this.lastAnalysedFrame = absFirst + T - 1;
    const r = Math.max(0, T - 1 - cfg.reportLagFrames);
    const reportAbs = absFirst + r;
    const level = this.levelDb(reportAbs);

    if (level < cfg.minLevelDb) {
      // too little signal: don't run the model at all
      this.commit(null, null, absFirst, reportAbs);
      return this.result({
        lowSignal: true,
        levelDb: level,
        chord: { name: "", pretty: "—", p: 0 },
        uncertain: false,
        candidates: [],
        inferenceMs: 0,
        windowFrames: T,
        chordTime: reportAbs * FRAME_SEC,
      });
    }

    const x = new Float32Array(T * N_OUT);
    for (let t = 0; t < T; t++) x.set(this.frames[first + t], t * N_OUT);
    const t0 = performance.now();
    const probs = await this.ensemble.run(x, T, cfg.models);
    const inferenceMs = performance.now() - t0;
    const obs = this.decoder.observations(probs);
    const path = this.decoder.viterbi(obs, T, false);

    const c = path[r];
    // average the posterior over the current segment (up to the last second of it)
    let s = r;
    while (s > 0 && path[s - 1] === c && r - s < Math.round(1 / FRAME_SEC)) s--;
    const a = Math.max(0, Math.min(s, r - 3));
    const post = this.decoder.meanPosterior(obs, a, r);
    const chord: Candidate = { name: this.names[c], pretty: this.prettyNames[c], p: post[c] };
    const uncertain = chord.p < cfg.uncertainBelow;
    const order = Array.from(post.keys()).sort((i, j) => post[j] - post[i]);
    const candidates = uncertain
      ? order.slice(0, cfg.candidates).map((i) => ({ name: this.names[i], pretty: this.prettyNames[i], p: post[i] }))
      : [];

    this.commit(path, obs, absFirst, reportAbs);
    return this.result({
      lowSignal: false,
      levelDb: level,
      chord,
      uncertain,
      candidates,
      inferenceMs,
      windowFrames: T,
      chordTime: reportAbs * FRAME_SEC,
    });
  }

  private result(
    r: Pick<AnalysisResult, "lowSignal" | "levelDb" | "chord" | "uncertain" | "candidates" | "inferenceMs" | "windowFrames" | "chordTime">,
  ): AnalysisResult {
    return {
      ...r,
      tuning: this.tuningState,
      audioTime: this.samples22k / SR,
      models: Math.min(this.config.models, this.ensemble.size),
      key: this.key.state(this.vocab.noteNames),
      timeline: this.timeline.slice(-300).map((g) => this.segmentOut(g)),
      series: this.series(this.committedUpTo),
    };
  }

  private candidate(i: number, p: number): Candidate {
    return { name: this.names[i], pretty: this.prettyNames[i], p };
  }

  private topAlternatives(g: Segment): { chord: number; p: number }[] {
    if (g.alts) return g.alts;
    if (!g.maxPost) return [];
    const m = g.maxPost;
    const best: { chord: number; p: number }[] = [];
    for (let i = 0; i < m.length; i++) {
      if (i === g.chord) continue;
      if (best.length < ALTERNATIVES || m[i] > best[best.length - 1].p) {
        best.push({ chord: i, p: m[i] });
        best.sort((x, y) => y.p - x.p);
        if (best.length > ALTERNATIVES) best.pop();
      }
    }
    return best;
  }

  private segmentOut(g: Segment): TimelineSegment {
    const quiet = g.chord === QUIET;
    return {
      start: g.start * FRAME_SEC,
      end: g.end * FRAME_SEC,
      name: quiet ? "" : this.names[g.chord],
      pretty: quiet ? "Too quiet" : this.prettyNames[g.chord],
      quiet,
      pMax: g.pMax,
      pMean: g.pSum / (g.end - g.start),
      alternatives: this.topAlternatives(g).map((a) => this.candidate(a.chord, a.p)),
    };
  }

  /** Level and certainty for the last SERIES_SEC seconds ending at absolute frame `endFrame`. */
  private series(endFrame: number): LevelSeries {
    const n = Math.floor(SERIES_SEC / FRAME_SEC / SERIES_DECIMATE);
    const levelDb: number[] = [];
    const certainty: number[] = [];
    for (let k = n - 1; k >= 0; k--) {
      const f = endFrame - k * SERIES_DECIMATE;
      const i = f - this.histBase;
      if (f < 0 || i < 0 || i >= this.power.length) {
        levelDb.push(NaN);
        certainty.push(NaN);
        continue;
      }
      levelDb.push(this.levelDb(f));
      certainty.push(this.certainty[i]);
    }
    return { end: endFrame * FRAME_SEC, step: FRAME_SEC * SERIES_DECIMATE, levelDb, certainty };
  }

  /**
   * Append frames up to `upTo` (absolute) to the timeline history. With no model output
   * (path null) or below the signal gate, frames are recorded as too quiet.
   */
  private commit(path: Int32Array | null, obs: Float32Array | null, absFirst: number, upTo: number): void {
    for (let f = Math.max(this.committedUpTo + 1, absFirst); f <= upTo; f++) {
      const quiet = !path || this.levelDb(f) < this.config.minLevelDb;
      const chord = quiet ? QUIET : path[f - absFirst];
      let p = NaN;
      let post: Float64Array | null = null;
      if (quiet) {
        this.key.add([], -1, -1, FRAME_SEC); // only lets older evidence fade
      } else {
        this.key.add(this.tones[chord], this.roots[chord], this.basses[chord], FRAME_SEC);
        const t = f - absFirst;
        post = this.decoder.meanPosterior(obs!, t, t);
        p = post[chord];
      }
      const hi = f - this.histBase;
      if (hi >= 0 && hi < this.certainty.length) this.certainty[hi] = p;

      const last = this.timeline[this.timeline.length - 1];
      if (last && last.chord === chord && last.end === f) {
        last.end = f + 1;
        if (!quiet) {
          last.pMax = Math.max(last.pMax, p);
          last.pSum += p;
          const m = last.maxPost!;
          for (let i = 0; i < m.length; i++) if (post![i] > m[i]) m[i] = post![i];
        }
      } else {
        if (last && !last.alts) {
          last.alts = this.topAlternatives(last); // freeze the closed segment
          delete last.maxPost;
        }
        this.timeline.push({
          start: f,
          end: f + 1,
          chord,
          pMax: quiet ? 0 : p,
          pSum: quiet ? 0 : p,
          maxPost: post ? Float32Array.from(post) : undefined,
        });
      }
    }
    this.committedUpTo = Math.max(this.committedUpTo, upTo);
    if (this.timeline.length > 2000) this.timeline.splice(0, this.timeline.length - 2000);
  }
}

/**
 * Derived from lv-chordia (MIT License, (c) 2023 Music X Lab); see THIRD_PARTY_NOTICES.md.
 *
 * Port of lv-chordia's XHMMDecoder (extractors/xhmm_ismir.py, no beat information):
 * per-frame chord log-likelihoods from the factored model heads, Viterbi smoothing with a
 * fixed chord-change penalty, plus per-frame posteriors used for the confidence display.
 *
 * Arithmetic mirrors the float32 numpy original (Math.fround at each step) so labels match
 * the Python pipeline exactly on identical model outputs.
 */
import type { VocabChord } from "./vocab";

/** Ensemble-averaged softmax outputs: parts[i] is [T, dims[i]] row-major. */
export interface ComponentProbs {
  T: number;
  dims: number[];
  parts: Float32Array[];
}

const f = Math.fround;

export class ChordDecoder {
  readonly n: number;

  constructor(readonly chords: VocabChord[], readonly changePenalty = 30) {
    this.n = chords.length;
  }

  /** [T, n] log-likelihood of each chord per frame (get_chord_tag_obs). */
  observations(p: ComponentProbs): Float32Array {
    const { T, dims, parts } = p;
    const logs = parts.map((a) => Float32Array.from(a, (v) => f(Math.log(v))));
    const out = new Float32Array(T * this.n);
    for (let t = 0; t < T; t++) {
      for (let c = 0; c < this.n; c++) {
        const idx = this.chords[c].idx;
        let acc = logs[0][t * dims[0] + idx[0]];
        acc = f(acc + logs[1][t * dims[1] + idx[1]]);
        for (let i = 2; i < 6; i++) {
          if (idx[i] >= 0) acc = f(acc + logs[i][t * dims[i] + idx[i]]);
        }
        out[t * this.n + c] = acc;
      }
    }
    return out;
  }

  /**
   * Most likely chord index per frame. `startInN` reproduces the original, which forces the
   * path to begin in "N" (right for whole songs; for a sliding live window we start free).
   */
  viterbi(obs: Float32Array, T: number, startInN = false): Int32Array {
    const n = this.n;
    const pen = this.changePenalty;
    let prev = new Float32Array(n);
    let cur = new Float32Array(n);
    const pre = new Int32Array(T * n);
    const maxAt = new Int32Array(T);
    const argmax = (a: Float32Array) => {
      let best = 0;
      for (let i = 1; i < a.length; i++) if (a[i] > a[best]) best = i;
      return best;
    };
    for (let c = 0; c < n; c++) prev[c] = startInN && c > 0 ? -Infinity : obs[c];
    maxAt[0] = argmax(prev);
    for (let t = 1; t < T; t++) {
      const m = maxAt[t - 1];
      const diff = f(prev[m] - pen);
      const row = t * n;
      for (let c = 0; c < n; c++) {
        const same = prev[c];
        if (same > diff) {
          cur[c] = f(same + obs[row + c]);
          pre[row + c] = c;
        } else {
          cur[c] = f(diff + obs[row + c]);
          pre[row + c] = m;
        }
      }
      maxAt[t] = argmax(cur);
      [prev, cur] = [cur, prev];
    }
    const path = new Int32Array(T);
    path[T - 1] = maxAt[T - 1];
    for (let t = T - 2; t >= 0; t--) path[t] = pre[(t + 1) * n + path[t + 1]];
    return path;
  }

  /** Mean over frames [t0, t1] of the per-frame posterior P(chord | frame) (softmax of obs). */
  meanPosterior(obs: Float32Array, t0: number, t1: number): Float64Array {
    const n = this.n;
    const acc = new Float64Array(n);
    for (let t = t0; t <= t1; t++) {
      const row = t * n;
      let max = -Infinity;
      for (let c = 0; c < n; c++) max = Math.max(max, obs[row + c]);
      let z = 0;
      for (let c = 0; c < n; c++) z += Math.exp(obs[row + c] - max);
      for (let c = 0; c < n; c++) acc[c] += Math.exp(obs[row + c] - max) / z;
    }
    const k = t1 - t0 + 1;
    for (let c = 0; c < n; c++) acc[c] /= k;
    return acc;
  }
}

/** Collapse a frame path into [startFrame, endFrame) segments (decode_to_chordlab). */
export function segments(path: Int32Array): { start: number; end: number; chord: number }[] {
  const out: { start: number; end: number; chord: number }[] = [];
  let s = 0;
  for (let i = 0; i < path.length; i++) {
    if (i + 1 === path.length || path[i + 1] !== path[i]) {
      out.push({ start: s, end: i + 1, chord: path[i] });
      s = i + 1;
    }
  }
  return out;
}

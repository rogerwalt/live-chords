/**
 * Derived from librosa (ISC License, (c) librosa development team); see THIRD_PARTY_NOTICES.md.
 *
 * Streaming port of the lv-chordia feature: |librosa.hybrid_cqt(y, sr=22050, hop_length=512,
 * fmin=F#0, n_bins=288, bins_per_octave=36)|, of which ChordNet uses bins 18..269.
 *
 * librosa's hybrid CQT splits bins in two:
 *  - "pseudo" bins (short filters, <= 512 samples): |STFT(hann, n_fft=1024)| projected onto
 *    the magnitude spectra of the CQT kernels.
 *  - "full" bins: complex inner product of the signal with L1-normalized, Hann-windowed
 *    complex exponentials, computed octave by octave on a progressively 2x-decimated signal,
 *    scaled by sqrt(filter length). We evaluate the same inner product in the time domain,
 *    which is equal (by Parseval) to librosa's FFT-domain evaluation up to its 1% kernel
 *    sparsification. Decimation level per bin is chosen so it never adds latency beyond the
 *    lowest bin's half window.
 *
 * Frame i is centred at sample i*hop and is emitted once all samples it depends on exist.
 */
import { FFT, hannPeriodic } from "./fft";
import { Decimator2, SampleBuffer } from "./stream";

export const SR = 22050;
export const HOP = 512;
export const BPO = 36;
export const N_BINS = 288;
export const BIN_LO = 18; // ChordNet input = cqt[:, 18:270]
export const BIN_HI = 270;
export const N_OUT = BIN_HI - BIN_LO; // 252
export const FMIN_F_SHARP_0 = 440 * Math.pow(2, (18 - 69) / 12);

const MAX_LEVEL = 8;
// librosa downsamples an octave only if its top frequency is <= 40% of the new rate
const MAX_F_OVER_RATE = 0.4;

interface FullKernel {
  out: number; // output index (bin - BIN_LO)
  level: number;
  n0: number; // offset of first tap relative to frame centre, in level samples
  wr: Float32Array;
  wi: Float32Array;
  scale: number;
}

interface PseudoKernel {
  out: number;
  idx: Uint16Array; // non-zero FFT bins after sparsification
  mag: Float32Array;
}

/** librosa.filters._relative_bandwidth for equally spaced bins. */
function relativeBandwidth(bpo: number): number {
  const r = Math.pow(2, 2 / bpo);
  return (r - 1) / (r + 1);
}

/** librosa.util.sparsify_rows on one row of magnitudes (in place). */
function sparsify(mag: Float64Array, quantile = 0.01): void {
  const sorted = Float64Array.from(mag).sort();
  let norm = 0;
  for (const v of sorted) norm += v;
  let cum = 0, j = 0;
  for (; j < sorted.length; j++) {
    cum += sorted[j] / norm;
    if (cum >= quantile) break;
  }
  const thr = sorted[Math.min(j, sorted.length - 1)];
  for (let i = 0; i < mag.length; i++) if (mag[i] < thr) mag[i] = 0;
}

export class StreamingCQT {
  private readonly levels: SampleBuffer[] = [];
  private readonly decimators: Decimator2[] = [];
  private full: FullKernel[] = [];
  private pseudo: PseudoKernel[] = [];
  private nFft = 1024;
  private fft!: FFT;
  private stftWin!: Float64Array;
  /** per level: max index (relative to frame centre, level samples) any kernel reads */
  private ahead: number[] = [];
  private behind: number[] = [];
  private nextFrame = 0;
  private re!: Float64Array;
  private im!: Float64Array;
  private scratch = new Float32Array(1 << 16);
  tuningCents = 0;
  /** samples (at 22.05 kHz) of lookahead a frame needs beyond its centre */
  latencySamples = 0;

  constructor(tuningCents = 0) {
    this.levels.push(new SampleBuffer());
    for (let j = 1; j <= MAX_LEVEL; j++) {
      const buf = new SampleBuffer();
      this.decimators.push(new Decimator2(this.levels[j - 1], buf));
      this.levels.push(buf);
    }
    this.setTuning(tuningCents);
  }

  /** Index of the next frame to be emitted. */
  get frameIndex(): number {
    return this.nextFrame;
  }

  /** Rebuild kernels for a new tuning (deviation from A440 in cents). Affects future frames only. */
  setTuning(cents: number): void {
    this.tuningCents = cents;
    const fmin = FMIN_F_SHARP_0 * Math.pow(2, cents / 1200);
    const alpha = relativeBandwidth(BPO);
    const Q = 1 / alpha;
    const freqs: number[] = [];
    const lengths: number[] = [];
    for (let k = 0; k < N_BINS; k++) {
      freqs.push(fmin * Math.pow(2, k / BPO));
      lengths.push((Q * SR) / freqs[k]);
    }
    const isPseudo = (k: number) => Math.pow(2, Math.ceil(Math.log2(lengths[k]))) < 2 * HOP;

    // ---- pseudo-CQT part (librosa.pseudo_cqt) ----
    let maxPseudoLen = 0;
    for (let k = 0; k < N_BINS; k++) if (isPseudo(k)) maxPseudoLen = Math.max(maxPseudoLen, lengths[k]);
    let nFft = Math.pow(2, Math.ceil(Math.log2(Math.max(maxPseudoLen, 1))));
    nFft = Math.max(nFft, Math.pow(2, 1 + Math.ceil(Math.log2(HOP))));
    this.nFft = nFft;
    this.fft = new FFT(nFft);
    this.stftWin = hannPeriodic(nFft);
    this.re = new Float64Array(nFft);
    this.im = new Float64Array(nFft);
    this.pseudo = [];
    for (let k = BIN_LO; k < BIN_HI; k++) {
      if (!isPseudo(k)) continue;
      const L = lengths[k];
      const n0 = Math.floor(-L / 2), n1 = Math.floor(L / 2), M = n1 - n0;
      const w = hannPeriodic(M);
      let wsum = 0;
      for (const v of w) wsum += v;
      const re = new Float64Array(nFft), im = new Float64Array(nFft);
      for (let i = 0; i < M; i++) {
        const ph = (2 * Math.PI * freqs[k] * (n0 + i)) / SR;
        const a = (w[i] / wsum) * (L / nFft);
        re[i] = a * Math.cos(ph);
        im[i] = a * Math.sin(ph);
      }
      this.fft.transform(re, im); // |FFT| is placement-invariant, so no centring needed
      const mag = new Float64Array(nFft / 2 + 1);
      for (let i = 0; i <= nFft / 2; i++) mag[i] = Math.hypot(re[i], im[i]);
      sparsify(mag);
      const idx: number[] = [], val: number[] = [];
      mag.forEach((v, i) => { if (v > 0) { idx.push(i); val.push(v / Math.sqrt(nFft)); } });
      this.pseudo.push({ out: k - BIN_LO, idx: Uint16Array.from(idx), mag: Float32Array.from(val) });
    }

    // ---- full CQT part (librosa.cqt), time domain on decimated signals ----
    const chainLookahead = (j: number) => Decimator2.HALF * (Math.pow(2, j) - 1);
    const halfWin = (L: number) => Math.floor(L / 2);
    let lowestFull = BIN_LO;
    while (isPseudo(lowestFull)) lowestFull++;
    const targetLag = Math.max(halfWin(lengths[lowestFull]), nFft / 2);
    this.full = [];
    this.ahead = new Array(MAX_LEVEL + 1).fill(-Infinity);
    this.behind = new Array(MAX_LEVEL + 1).fill(Infinity);
    for (let k = BIN_LO; k < BIN_HI; k++) {
      if (isPseudo(k)) continue;
      let level = 0;
      for (let j = MAX_LEVEL; j > 0; j--) {
        const rate = SR / Math.pow(2, j);
        const lag = (halfWin((Q * rate) / freqs[k]) + 1) * Math.pow(2, j) + chainLookahead(j);
        if (freqs[k] <= MAX_F_OVER_RATE * rate && lag <= targetLag) { level = j; break; }
      }
      const rate = SR / Math.pow(2, level);
      const L = (Q * rate) / freqs[k];
      const n0 = Math.floor(-L / 2), n1 = Math.floor(L / 2), M = n1 - n0;
      const w = hannPeriodic(M);
      let wsum = 0;
      for (const v of w) wsum += v;
      const wr = new Float32Array(M), wi = new Float32Array(M);
      for (let i = 0; i < M; i++) {
        const ph = (2 * Math.PI * freqs[k] * (n0 + i)) / rate;
        wr[i] = (w[i] / wsum) * Math.cos(ph);
        wi[i] = (w[i] / wsum) * Math.sin(ph);
      }
      this.full.push({ out: k - BIN_LO, level, n0, wr, wi, scale: Math.sqrt(lengths[k]) });
      this.ahead[level] = Math.max(this.ahead[level], n0 + M - 1);
      this.behind[level] = Math.min(this.behind[level], n0);
    }
    this.ahead[0] = Math.max(this.ahead[0], nFft / 2 - 1);
    this.behind[0] = Math.min(this.behind[0], -nFft / 2);
    this.latencySamples = 0;
    for (let j = 0; j <= MAX_LEVEL; j++) {
      if (this.ahead[j] === -Infinity) continue;
      this.latencySamples = Math.max(this.latencySamples, this.ahead[j] * Math.pow(2, j) + chainLookahead(j) + 1);
    }
  }

  /** Complex multiply-adds per frame (for diagnostics). */
  get costPerFrame(): number {
    return this.full.reduce((s, k) => s + k.wr.length, 0) + this.nFft * Math.log2(this.nFft);
  }

  private frameReady(i: number): boolean {
    for (let j = 0; j <= MAX_LEVEL; j++) {
      if (this.ahead[j] === -Infinity) continue;
      const c = (i * HOP) >> j;
      if (this.levels[j].end <= c + this.ahead[j]) return false;
    }
    return true;
  }

  private computeFrame(i: number): Float32Array {
    const out = new Float32Array(N_OUT);
    // pseudo part
    const { nFft, re, im, stftWin } = this;
    const x = this.levels[0].slice(i * HOP - nFft / 2, nFft, this.scratch);
    for (let n = 0; n < nFft; n++) { re[n] = x[n] * stftWin[n]; im[n] = 0; }
    this.fft.transform(re, im);
    const half = nFft / 2 + 1;
    const mag = new Float64Array(half);
    for (let n = 0; n < half; n++) mag[n] = Math.hypot(re[n], im[n]);
    for (const p of this.pseudo) {
      let acc = 0;
      for (let t = 0; t < p.idx.length; t++) acc += p.mag[t] * mag[p.idx[t]];
      out[p.out] = acc;
    }
    // full part
    for (const k of this.full) {
      const c = (i * HOP) >> k.level;
      const seg = this.levels[k.level].slice(c + k.n0, k.wr.length, this.scratch);
      let sr = 0, si = 0;
      const { wr, wi } = k;
      for (let n = 0; n < wr.length; n++) { sr += wr[n] * seg[n]; si += wi[n] * seg[n]; }
      out[k.out] = k.scale * Math.hypot(sr, si);
    }
    return out;
  }

  /** Feed 22.05 kHz samples; returns newly completed frames (each N_OUT magnitudes). */
  push(x: Float32Array): Float32Array[] {
    this.levels[0].append(x);
    for (const d of this.decimators) d.pump();
    const frames: Float32Array[] = [];
    while (this.frameReady(this.nextFrame)) frames.push(this.computeFrame(this.nextFrame++));
    // keep what future frames (and future tuning changes) may still read, plus decimator history
    for (let j = 0; j <= MAX_LEVEL; j++) {
      const c = (this.nextFrame * HOP) >> j;
      const back = Math.max(this.behind[j] === Infinity ? 0 : -this.behind[j], 4096 >> j) * 2;
      this.levels[j].trimBefore(c - back - 2 * Decimator2.HALF - 2);
    }
    return frames;
  }
}

/**
 * Derived from librosa (ISC License, (c) librosa development team); see THIRD_PARTY_NOTICES.md.
 *
 * Running tuning estimate (deviation of the reference A4 from 440 Hz, in cents).
 *
 * Per hop: spectral peaks of a 2048-point Hann STFT in 150-4000 Hz, above 10% of the frame
 * maximum, refined by parabolic interpolation (as librosa.piptrack). Each peak's deviation
 * from the nearest equal-tempered semitone (relative to A440) is accumulated as a unit
 * phasor (circular statistics, so +49 and -49 cents are neighbours) with exponential
 * forgetting. A prior pinned at 0 cents makes the estimate start at 440 Hz and move only
 * once enough evidence has been heard.
 */
import { FFT, hannPeriodic } from "./fft";
import { SampleBuffer } from "./stream";

export interface TuningState {
  cents: number; // estimated deviation from A440, in (-50, 50]
  a4: number; // estimated A4 in Hz
  confidence: number; // 0..1, how settled the estimate is
  peaks: number; // effective number of recent peaks supporting it
}

export class TuningEstimator {
  private readonly nFft = 2048;
  private readonly hop = 512;
  private readonly fft = new FFT(this.nFft);
  private readonly win = hannPeriodic(this.nFft);
  private readonly re = new Float64Array(this.nFft);
  private readonly im = new Float64Array(this.nFft);
  private readonly mag = new Float64Array(this.nFft / 2 + 1);
  private readonly buf = new SampleBuffer();
  private nextHopEnd: number;
  private sx = 0;
  private sy = 0;
  private n = 0;
  private readonly decay: number;
  /** frames quieter than this (dBFS, RMS) are ignored */
  minLevelDb = -70;

  /**
   * @param sr sample rate of pushed audio
   * @param timeConstant seconds of memory for the running estimate
   * @param priorWeight pseudo-count of peaks pinned at 440 Hz
   */
  constructor(private readonly sr: number, timeConstant = 30, private readonly priorWeight = 150) {
    this.decay = Math.exp(-this.hop / sr / timeConstant);
    this.nextHopEnd = this.nFft;
  }

  push(x: Float32Array): void {
    this.buf.append(x);
    while (this.buf.end >= this.nextHopEnd) {
      this.analyse(this.nextHopEnd - this.nFft);
      this.nextHopEnd += this.hop;
    }
    this.buf.trimBefore(this.nextHopEnd - this.nFft);
  }

  private analyse(start: number): void {
    const x = this.buf.slice(start, this.nFft);
    const { re, im, mag, win, nFft, sr } = this;
    let energy = 0;
    for (let i = 0; i < nFft; i++) { re[i] = x[i] * win[i]; im[i] = 0; energy += x[i] * x[i]; }
    // decay always, so stale evidence fades even through silence
    this.sx *= this.decay; this.sy *= this.decay; this.n *= this.decay;
    if (10 * Math.log10(energy / nFft + 1e-12) < this.minLevelDb) return; // too quiet: nothing to learn
    this.fft.transform(re, im);
    let max = 0;
    for (let k = 0; k < mag.length; k++) { mag[k] = Math.hypot(re[k], im[k]); max = Math.max(max, mag[k]); }
    const kLo = Math.ceil((150 * nFft) / sr), kHi = Math.floor((4000 * nFft) / sr);
    const thr = 0.1 * max;
    const found: { f: number; m: number }[] = [];
    for (let k = Math.max(kLo, 1); k < Math.min(kHi, mag.length - 1); k++) {
      const c = mag[k];
      if (c <= thr || c < mag[k - 1] || c <= mag[k + 1]) continue;
      const a = mag[k + 1] + mag[k - 1] - 2 * c;
      const b = 0.5 * (mag[k + 1] - mag[k - 1]);
      const shift = Math.abs(b) < Math.abs(a) ? -b / a : 0;
      found.push({ f: ((k + shift) * sr) / nFft, m: c + 0.5 * b * shift });
    }
    if (found.length === 0) return;
    // like librosa.estimate_tuning: only the stronger half of the peaks count
    const sorted = found.map((p) => p.m).sort((a, b) => a - b);
    const median = sorted[(sorted.length - 1) >> 1];
    for (const p of found) {
      if (p.m < median) continue;
      const semis = 12 * Math.log2(p.f / 440);
      const ph = 2 * Math.PI * (semis - Math.round(semis));
      this.sx += Math.cos(ph);
      this.sy += Math.sin(ph);
      this.n += 1;
    }
  }

  get state(): TuningState {
    const sx = this.sx + this.priorWeight;
    const cents = (100 * Math.atan2(this.sy, sx)) / (2 * Math.PI);
    // resultant length of the data alone (how consistent peaks are), scaled by how much data
    const r = this.n > 0 ? Math.hypot(this.sx, this.sy) / this.n : 0;
    const amount = this.n / (this.n + this.priorWeight);
    return {
      cents,
      a4: 440 * Math.pow(2, cents / 1200),
      confidence: Math.max(0, Math.min(1, r * amount)),
      peaks: this.n,
    };
  }
}

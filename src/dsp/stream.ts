/**
 * Streaming sample buffers and multirate filters.
 *
 * All streams are addressed by absolute sample index since stream start; samples before
 * index 0 read as zero (matching librosa's centered, zero-padded framing at signal start).
 */

/** Growable buffer of a sample stream, addressed by absolute index, with old samples trimmable. */
export class SampleBuffer {
  private data = new Float32Array(1 << 14);
  /** absolute index of data[0] */
  private offset = 0;
  private len = 0;

  /** absolute index one past the newest sample */
  get end(): number {
    return this.offset + this.len;
  }

  append(x: ArrayLike<number>): void {
    if (this.len + x.length > this.data.length) {
      const grown = new Float32Array(Math.max(this.data.length * 2, this.len + x.length));
      grown.set(this.data.subarray(0, this.len));
      this.data = grown;
    }
    this.data.set(x as Float32Array, this.len);
    this.len += x.length;
  }

  push(v: number): void {
    if (this.len === this.data.length) {
      const grown = new Float32Array(this.data.length * 2);
      grown.set(this.data);
      this.data = grown;
    }
    this.data[this.len++] = v;
  }

  at(i: number): number {
    const k = i - this.offset;
    return k >= 0 && k < this.len ? this.data[k] : 0;
  }

  /**
   * Samples [start, start + n) as a contiguous array. Zero-filled where they precede the
   * stream or were trimmed. Returns a view (no copy) when possible.
   */
  slice(start: number, n: number, scratch?: Float32Array): Float32Array {
    const k = start - this.offset;
    if (k >= 0 && k + n <= this.len) return this.data.subarray(k, k + n);
    const out = scratch && scratch.length >= n ? scratch.subarray(0, n) : new Float32Array(n);
    out.fill(0);
    for (let i = 0; i < n; i++) {
      const j = k + i;
      if (j >= 0 && j < this.len) out[i] = this.data[j];
    }
    return out;
  }

  /** Drop samples with absolute index < i. */
  trimBefore(i: number): void {
    const drop = Math.min(this.len, i - this.offset);
    if (drop <= 0) return;
    this.data.copyWithin(0, drop, this.len);
    this.len -= drop;
    this.offset += drop;
  }
}

/** Zeroth-order modified Bessel function of the first kind (for Kaiser windows). */
function besselI0(x: number): number {
  let sum = 1, term = 1;
  const q = (x * x) / 4;
  for (let k = 1; k < 50; k++) {
    term *= q / (k * k);
    sum += term;
    if (term < 1e-12 * sum) break;
  }
  return sum;
}

function kaiser(t: number, beta: number): number {
  // t in [-1, 1]
  if (t <= -1 || t >= 1) return 0;
  return besselI0(beta * Math.sqrt(1 - t * t)) / besselI0(beta);
}

function sinc(x: number): number {
  if (x === 0) return 1;
  const px = Math.PI * x;
  return Math.sin(px) / px;
}

/**
 * Arbitrary-ratio streaming resampler (Kaiser-windowed sinc, table lookup with linear
 * interpolation). Used to bring the microphone rate (typically 44.1/48 kHz) to 22.05 kHz.
 */
export class StreamingResampler {
  private readonly ratio: number; // input samples per output sample
  private readonly halfWidth: number; // kernel half width in input samples
  private readonly table: Float32Array;
  private readonly tableRes = 256; // table entries per input sample
  private readonly input = new SampleBuffer();
  private nextOut = 0;

  constructor(readonly inRate: number, readonly outRate: number, halfZeros = 16, beta = 8.6) {
    this.ratio = inRate / outRate;
    // cutoff (cycles per input sample): a bit below the lower Nyquist
    const fc = (0.5 * Math.min(inRate, outRate) * 0.94) / inRate;
    this.halfWidth = Math.ceil(halfZeros / (2 * fc));
    const n = this.halfWidth * this.tableRes + 2;
    this.table = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const x = i / this.tableRes;
      this.table[i] = 2 * fc * sinc(2 * fc * x) * kaiser(x / this.halfWidth, beta);
    }
  }

  /** Feed input samples; returns the output samples that became computable. */
  process(chunk: Float32Array): Float32Array {
    if (this.inRate === this.outRate) return chunk;
    this.input.append(chunk);
    const end = this.input.end;
    const W = this.halfWidth;
    const out: number[] = [];
    for (;;) {
      const p = this.nextOut * this.ratio;
      const base = Math.floor(p);
      if (base + W >= end) break;
      const frac = p - base;
      let acc = 0;
      for (let k = -W + 1; k <= W; k++) {
        const x = Math.abs(k - frac) * this.tableRes;
        const xi = x | 0;
        if (xi + 1 >= this.table.length) continue;
        const h = this.table[xi] + (this.table[xi + 1] - this.table[xi]) * (x - xi);
        acc += h * this.input.at(base + k);
      }
      out.push(acc);
      this.nextOut++;
    }
    this.input.trimBefore(Math.floor(this.nextOut * this.ratio) - W - 1);
    return Float32Array.from(out);
  }
}

/** Zero-phase low-pass + decimate-by-2 stage (linear-phase FIR, output m aligned with input 2m). */
export class Decimator2 {
  static readonly HALF = 31; // taps on each side
  private static taps: Float32Array | null = null;
  private nextOut = 0;

  constructor(private readonly input: SampleBuffer, readonly output: SampleBuffer) {}

  static get kernel(): Float32Array {
    if (!Decimator2.taps) {
      // cutoff 0.25 cycles/sample (new Nyquist); passband to ~0.2, stopband from ~0.3
      const H = Decimator2.HALF;
      const h = new Float32Array(2 * H + 1);
      let sum = 0;
      for (let k = -H; k <= H; k++) {
        const v = 0.5 * sinc(0.5 * k) * kaiser(k / (H + 1), 8);
        h[k + H] = v;
        sum += v;
      }
      for (let i = 0; i < h.length; i++) h[i] /= sum; // unity DC gain
      Decimator2.taps = h;
    }
    return Decimator2.taps;
  }

  /** Produce all output samples whose inputs are available. */
  pump(): void {
    const h = Decimator2.kernel;
    const H = Decimator2.HALF;
    const end = this.input.end;
    while (2 * this.nextOut + H < end) {
      const c = 2 * this.nextOut;
      const x = this.input.slice(c - H, 2 * H + 1);
      let acc = 0;
      for (let i = 0; i < h.length; i++) acc += h[i] * x[i];
      this.output.push(acc);
      this.nextOut++;
    }
  }
}

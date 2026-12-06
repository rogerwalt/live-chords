/**
 * Running key estimate from the recognised chords.
 *
 * Every committed frame adds its chord tones (root and bass weighted extra) to a 12-bin
 * pitch-class profile that decays with a ~30 s time constant, so modulations are followed.
 * The profile is correlated with the 24 rotated Krumhansl-Kessler key profiles; a softmax of
 * those correlations, scaled by how much music has been heard, gives the certainty.
 */
const MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
const MINOR = [6.33, 2.68, 3.52, 5.38, 2.6, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];

export interface KeyCandidate {
  tonic: number; // pitch class
  mode: "major" | "minor";
  name: string; // "G major"
  p: number; // certainty 0..1
}

export interface KeyState {
  key: KeyCandidate | null; // null until anything tonal has been heard
  candidates: KeyCandidate[]; // top 3
}

function pearson(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let ma = 0, mb = 0;
  for (let i = 0; i < 12; i++) { ma += a[i]; mb += b[i]; }
  ma /= 12; mb /= 12;
  let ab = 0, aa = 0, bb = 0;
  for (let i = 0; i < 12; i++) {
    const x = a[i] - ma, y = b[i] - mb;
    ab += x * y; aa += x * x; bb += y * y;
  }
  return aa > 0 && bb > 0 ? ab / Math.sqrt(aa * bb) : 0;
}

export class KeyEstimator {
  private readonly pcp = new Float64Array(12);
  private evidence = 0; // decayed seconds of chords heard

  /**
   * @param timeConstant seconds of memory
   * @param sharpness softmax inverse temperature on correlations
   * @param fullEvidence seconds of chords after which certainty is no longer discounted
   */
  constructor(private readonly timeConstant = 30, private readonly sharpness = 18, private readonly fullEvidence = 6) {}

  /** Add `dt` seconds of a chord (empty tones = no chord, only decays). */
  add(tones: number[], root: number, bass: number, dt: number): void {
    const d = Math.exp(-dt / this.timeConstant);
    for (let i = 0; i < 12; i++) this.pcp[i] *= d;
    this.evidence *= d;
    if (tones.length === 0) return;
    for (const t of tones) this.pcp[t] += dt;
    this.pcp[root] += 0.5 * dt;
    if (bass >= 0) this.pcp[bass] += 0.5 * dt;
    this.evidence += dt;
  }

  state(noteNames: string[]): KeyState {
    if (this.evidence < 0.5) return { key: null, candidates: [] };
    const scores: { tonic: number; mode: "major" | "minor"; r: number }[] = [];
    const rot = new Float64Array(12);
    for (const [mode, prof] of [["major", MAJOR], ["minor", MINOR]] as const) {
      for (let tonic = 0; tonic < 12; tonic++) {
        for (let i = 0; i < 12; i++) rot[(i + tonic) % 12] = prof[i];
        scores.push({ tonic, mode, r: pearson(this.pcp, rot) });
      }
    }
    const max = Math.max(...scores.map((s) => s.r));
    const z = scores.reduce((s, k) => s + Math.exp(this.sharpness * (k.r - max)), 0);
    const amount = 1 - Math.exp(-this.evidence / this.fullEvidence);
    const ranked = scores
      .map((s) => ({
        tonic: s.tonic,
        mode: s.mode,
        name: `${noteNames[s.tonic]} ${s.mode}`,
        p: (amount * Math.exp(this.sharpness * (s.r - max))) / z,
      }))
      .sort((a, b) => b.p - a.p);
    return { key: ranked[0], candidates: ranked.slice(0, 3) };
  }
}

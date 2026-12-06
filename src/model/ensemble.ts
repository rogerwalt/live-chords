/**
 * The 5-model ChordNet ensemble (ONNX, exported by tools/export_models.py), run with
 * onnxruntime. The `ort` module is injected so the same code runs on onnxruntime-web in
 * the browser and onnxruntime-node in the validation script.
 */
import type { ComponentProbs } from "./decoder";
import { N_OUT } from "../dsp/cqt";

const OUTPUTS = ["triad", "bass", "sev", "nin", "ele", "thi"] as const;

/** Minimal surface of onnxruntime-web / onnxruntime-node that we use. */
export interface OrtLike {
  InferenceSession: {
    create(model: Uint8Array, options?: object): Promise<SessionLike>;
  };
  Tensor: new (type: "float32", data: Float32Array, dims: number[]) => unknown;
}
interface SessionLike {
  run(feeds: Record<string, unknown>): Promise<Record<string, { data: unknown; dims: readonly number[] }>>;
}

export class ChordNetEnsemble {
  private constructor(private readonly ort: OrtLike, private readonly sessions: SessionLike[]) {}

  static async create(ort: OrtLike, models: Uint8Array[], sessionOptions: object = {}): Promise<ChordNetEnsemble> {
    const sessions: SessionLike[] = [];
    for (const m of models) sessions.push(await ort.InferenceSession.create(m, sessionOptions));
    return new ChordNetEnsemble(ort, sessions);
  }

  get size(): number {
    return this.sessions.length;
  }

  /**
   * @param cqt [T, 252] row-major CQT magnitudes (bins 18..269)
   * @param nModels how many ensemble members to average (1..5); lv-chordia uses all 5
   */
  async run(cqt: Float32Array, T: number, nModels = this.sessions.length): Promise<ComponentProbs> {
    const use = this.sessions.slice(0, Math.max(1, Math.min(nModels, this.sessions.length)));
    let parts: Float32Array[] | null = null;
    let dims: number[] = [];
    for (const s of use) {
      const input = new this.ort.Tensor("float32", cqt, [1, T, N_OUT]);
      const res = await s.run({ cqt: input });
      const outs = OUTPUTS.map((k) => res[k].data as Float32Array);
      if (!parts) {
        parts = outs.map((o) => Float32Array.from(o));
        dims = OUTPUTS.map((k) => res[k].dims[1]);
      } else {
        for (let i = 0; i < parts.length; i++) for (let j = 0; j < parts[i].length; j++) parts[i][j] += outs[i][j];
      }
    }
    for (const p of parts!) for (let j = 0; j < p.length; j++) p[j] /= use.length;
    return { T, dims, parts: parts! };
  }
}

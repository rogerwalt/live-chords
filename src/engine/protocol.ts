import type { AnalysisResult, EngineConfig } from "./live";
import type { TuningState } from "../dsp/tuning";

export type ToWorker =
  | { type: "init"; config: EngineConfig }
  | { type: "start"; inputRate: number; audio: MessagePort }
  | { type: "stop" }
  /** start over (fresh tuning, history, chord state); results then carry this generation */
  | { type: "reset"; gen: number }
  | { type: "config"; config: Partial<EngineConfig> };

export type FromWorker =
  | { type: "status"; text: string }
  | { type: "ready"; threads: number; loadMs: number }
  | { type: "tuning"; gen: number; tuning: TuningState & { appliedCents: number }; audioTime: number }
  | { type: "result"; gen: number; result: AnalysisResult }
  | { type: "error"; message: string };

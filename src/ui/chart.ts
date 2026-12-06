/**
 * Signal level and chord certainty over the last 30 s, drawn on a canvas that shares the
 * timeline's time axis (left edge = 30 s ago, right edge = the reported chord's time).
 */
import type { LevelSeries } from "../engine/live";

const DB_MIN = -80;
const DB_MAX = 0;
const SPAN = 30;

export interface ChartOptions {
  minLevelDb: number;
  uncertainBelow: number;
}

function cssVar(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

export function drawSignalChart(canvas: HTMLCanvasElement, s: LevelSeries | null, opt: ChartOptions): void {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const col = {
    line: cssVar("--line"), muted: cssVar("--muted"), accent: cssVar("--accent"),
    sure: cssVar("--sure"), unsure: cssVar("--unsure"),
  };
  const top = 8, bottom = h - 8, plotH = bottom - top;
  const yDb = (db: number) => top + (1 - (Math.max(DB_MIN, Math.min(DB_MAX, db)) - DB_MIN) / (DB_MAX - DB_MIN)) * plotH;
  const yP = (p: number) => top + (1 - p) * plotH;

  // grid
  ctx.strokeStyle = col.line;
  ctx.lineWidth = 1;
  for (const f of [0, 0.5, 1]) {
    const y = Math.round(top + f * plotH) + 0.5;
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
  }
  for (const t of [10, 20]) {
    const x = Math.round((t / SPAN) * w) + 0.5;
    ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, bottom); ctx.stroke();
  }

  // "too quiet" zone below the signal gate
  const yGate = yDb(opt.minLevelDb);
  ctx.fillStyle = "rgba(139,145,156,0.08)";
  ctx.fillRect(0, yGate, w, bottom - yGate);
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = col.muted;
  ctx.beginPath(); ctx.moveTo(0, Math.round(yGate) + 0.5); ctx.lineTo(w, Math.round(yGate) + 0.5); ctx.stroke();
  ctx.setLineDash([]);

  if (s && s.levelDb.length > 1) {
    const n = s.levelDb.length;
    const x = (i: number) => ((s.end - (n - 1 - i) * s.step - (s.end - SPAN)) / SPAN) * w;

    // level: filled area + line, broken where there is no data
    const runs: [number, number][] = [];
    let a = -1;
    for (let i = 0; i <= n; i++) {
      const ok = i < n && Number.isFinite(s.levelDb[i]);
      if (ok && a < 0) a = i;
      if (!ok && a >= 0) { runs.push([a, i - 1]); a = -1; }
    }
    for (const [i0, i1] of runs) {
      ctx.beginPath();
      ctx.moveTo(x(i0), bottom);
      for (let i = i0; i <= i1; i++) ctx.lineTo(x(i), yDb(s.levelDb[i]));
      ctx.lineTo(x(i1), bottom);
      ctx.closePath();
      ctx.fillStyle = "rgba(95,179,255,0.16)";
      ctx.fill();
      ctx.beginPath();
      for (let i = i0; i <= i1; i++) (i === i0 ? ctx.moveTo : ctx.lineTo).call(ctx, x(i), yDb(s.levelDb[i]));
      ctx.strokeStyle = col.accent;
      ctx.lineWidth = 1.25;
      ctx.stroke();
    }

    // certainty: green when sure, amber below the "unsure" threshold
    ctx.lineWidth = 2;
    ctx.lineJoin = "round";
    for (let i = 1; i < n; i++) {
      const p0 = s.certainty[i - 1], p1 = s.certainty[i];
      if (!Number.isFinite(p0) || !Number.isFinite(p1)) continue;
      ctx.strokeStyle = Math.min(p0, p1) < opt.uncertainBelow ? col.unsure : col.sure;
      ctx.beginPath(); ctx.moveTo(x(i - 1), yP(p0)); ctx.lineTo(x(i), yP(p1)); ctx.stroke();
    }
  }

  // axis labels inside the plot
  ctx.font = "11px system-ui, sans-serif";
  ctx.fillStyle = col.muted;
  ctx.textBaseline = "top";
  ctx.textAlign = "left";
  ctx.fillText("0 dB", 4, top + 2);
  ctx.textBaseline = "bottom";
  ctx.fillText(`${DB_MIN} dB`, 4, bottom - 2);
  ctx.fillText(`min ${opt.minLevelDb} dB`, 4, yGate - 2);
  ctx.textAlign = "right";
  ctx.textBaseline = "top";
  ctx.fillText("100%", w - 4, top + 2);
  ctx.textBaseline = "bottom";
  ctx.fillText("0%", w - 4, bottom - 2);
}

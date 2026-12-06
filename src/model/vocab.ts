/** Chord vocabularies exported from lv-chordia's XHMMDecoder (tools/export_models.py). */

export interface VocabChord {
  /** Harte-style label as lv-chordia prints it, e.g. "A:min7", "E:maj/3", "N" */
  name: string;
  /** root pitch class 0..11 (C=0), -1 for N */
  root: number;
  /** bass pitch class, -1 for N */
  bass: number;
  /** probability index into [triad, bass, 7th, 9th, 11th, 13th]; -1 = component not used */
  idx: [number, number, number, number, number, number];
}

export interface VocabFile {
  noteNames: string[];
  dims: number[]; // output sizes of the 6 model heads
  dicts: Record<string, VocabChord[]>;
}

export const DICTIONARIES = ["submission", "ismir2017", "full"] as const;
export type DictionaryName = (typeof DICTIONARIES)[number];

const QUALITY: Record<string, string> = {
  maj: "", min: "m", "7": "7", maj7: "maj7", min7: "m7", dim: "°", aug: "+", dim7: "°7",
  hdim7: "ø7", sus2: "sus2", sus4: "sus4", "sus4(b7)": "7sus4", "9": "9", maj9: "maj9",
  min9: "m9", "11": "11", "13": "13", maj6: "6", min6: "m6", minmaj7: "m(maj7)", "5": "5",
  "1": " (unison)", maj13: "maj13", min11: "m11", "7(#9)": "7♯9", "7(b9)": "7♭9",
  "sus4(b7,9)": "9sus4", "maj6(9)": "6/9", "maj(9)": "add9", "min(9)": "m(add9)",
};

/** Lead-sheet style name: "A:min7" -> "Am7", "E:maj/3" -> "E/G#", "N" -> "N.C." */
export function prettyChord(c: VocabChord, noteNames: string[]): string {
  if (c.name === "N" || c.root < 0) return "N.C.";
  const suffix = c.name.slice(c.name.indexOf(":") + 1).split("/")[0];
  const q = QUALITY[suffix] ?? `(${suffix})`;
  const root = noteNames[c.root];
  const bass = c.bass >= 0 && c.bass !== c.root ? "/" + noteNames[c.bass] : "";
  return root + q + bass;
}

const QUALITY_TONES: Record<string, number[]> = {
  maj: [0, 4, 7], min: [0, 3, 7], dim: [0, 3, 6], aug: [0, 4, 8], sus2: [0, 2, 7], sus4: [0, 5, 7],
  "7": [0, 4, 7, 10], maj7: [0, 4, 7, 11], min7: [0, 3, 7, 10], minmaj7: [0, 3, 7, 11],
  dim7: [0, 3, 6, 9], hdim7: [0, 3, 6, 10], maj6: [0, 4, 7, 9], min6: [0, 3, 7, 9],
  "9": [0, 4, 7, 10, 2], maj9: [0, 4, 7, 11, 2], min9: [0, 3, 7, 10, 2],
  "11": [0, 4, 7, 10, 2, 5], min11: [0, 3, 7, 10, 2, 5], "13": [0, 4, 7, 10, 2, 9],
  maj13: [0, 4, 7, 11, 2, 9], "5": [0, 7], "1": [0], "": [],
};
const DEGREE: Record<string, number> = { "1": 0, "2": 2, "3": 4, "4": 5, "5": 7, "6": 9, "7": 11, "9": 2, "11": 5, "13": 9 };

/** Pitch classes sounding in a chord, from its Harte label (e.g. "C:sus4(b7,9)" -> C F G Bb D). */
export function chordTones(c: VocabChord): number[] {
  if (c.root < 0) return [];
  const q = c.name.slice(c.name.indexOf(":") + 1).split("/")[0];
  const m = /^([^(]*)(?:\((.*)\))?$/.exec(q);
  const base = m?.[1] ?? "maj";
  const tones = new Set(QUALITY_TONES[base] ?? QUALITY_TONES.maj);
  for (const d of (m?.[2] ?? "").split(",").filter(Boolean)) {
    const dm = /^(\*)?([b#]*)(\d+)$/.exec(d.trim());
    if (!dm || DEGREE[dm[3]] === undefined) continue;
    const st = (DEGREE[dm[3]] + [...dm[2]].reduce((s, ch) => s + (ch === "#" ? 1 : -1), 0) + 12) % 12;
    if (dm[1]) tones.delete(st);
    else tones.add(st);
  }
  return [...tones].map((t) => (t + c.root) % 12);
}

/**
 * Roman numeral of a chord relative to a key.
 *
 * Degrees are spelled against the major scale of the tonic, also in minor keys
 * (i, ii°, ♭III, iv, v, ♭VI, ♭VII), so every numeral is unambiguous. Case follows the
 * chord's third (upper = major, lower = minor/diminished). Inversions use figured-bass
 * figures (⁶, ⁶₄; ⁶₅, ⁴₃, ⁴₂ for seventh chords); other bass notes are shown as /interval.
 */
const PC: Record<string, number> = { C: 0, "C#": 1, Db: 1, D: 2, "D#": 3, Eb: 3, E: 4, F: 5, "F#": 6, Gb: 6, G: 7, "G#": 8, Ab: 8, A: 9, "A#": 10, Bb: 10, B: 11 };
const DEGREE = ["I", "♭II", "II", "♭III", "III", "IV", "♯IV", "V", "♭VI", "VI", "♭VII", "VII"];

/** quality -> [lower case?, symbol, symbol when written with an inversion figure (sevenths only)] */
const QUALITY: Record<string, [boolean, string, string?]> = {
  maj: [false, ""], min: [true, ""], dim: [true, "°"], aug: [false, "+"],
  "7": [false, "7", ""], maj7: [false, "maj7", "maj"], min7: [true, "7", ""], minmaj7: [true, "(maj7)", "(maj)"],
  dim7: [true, "°7", "°"], hdim7: [true, "ø7", "ø"],
  maj6: [false, "6"], min6: [true, "6"], sus2: [false, "sus2"], sus4: [false, "sus4"], "sus4(b7)": [false, "7sus4"],
  "9": [false, "9"], maj9: [false, "maj9"], min9: [true, "9"], "11": [false, "11"], min11: [true, "11"],
  "13": [false, "13"], maj13: [false, "maj13"], "5": [false, "5"], "1": [false, ""],
};

export interface KeyRef {
  tonic: number; // pitch class
  mode: "major" | "minor";
}

export function romanNumeral(harte: string, key: KeyRef): string {
  if (harte === "N" || harte === "X") return "";
  const colon = harte.indexOf(":");
  const root = PC[harte.slice(0, colon)];
  if (root === undefined) return "";
  const [quality, bass] = harte.slice(colon + 1).split("/");
  const known = QUALITY[quality];
  const lower = known ? known[0] : /^(min|dim|hdim)/.test(quality);
  let degree = DEGREE[(root - key.tonic + 12) % 12];
  if (lower) degree = degree.toLowerCase();
  const sym = known ? known[1] : `(${quality})`;
  if (!bass || bass === "1") return degree + sym;
  const seventh = known?.[2] !== undefined;
  if (bass === "3" || bass === "b3") return degree + (seventh ? known![2] + "⁶₅" : sym + "⁶");
  if (bass === "5" || bass === "b5" || bass === "#5") return degree + (seventh ? known![2] + "⁴₃" : sym + "⁶₄");
  if (seventh && (bass === "7" || bass === "b7" || bass === "bb7")) return degree + known![2] + "⁴₂";
  return `${degree}${sym}/${bass.replace("b", "♭").replace("#", "♯")}`;
}

# Live Chords

Real-time chord recognition from the microphone, entirely in the browser. It is a port of
[lv-chordia](https://pypi.org/project/lv-chordia/) (Jiang et al., *Large-Vocabulary Chord
Transcription via Chord Structure Decomposition*, ISMIR 2019) to TypeScript + ONNX/WebAssembly.

**Live demo: https://rogerwalt.github.io/live-chords/** (Chrome, Edge, Firefox or Safari; allow microphone access)

- Shows the detected chord and how sure the model is (posterior probability).
- When it's unsure (below a threshold, default 70%), lists the top candidates with their probabilities.
- Always shows the current tuning (A4 in Hz and cents from 440). It starts at 440 Hz and
  updates continuously; the analysis is re-tuned on the fly.
- Estimates the key (with certainty and runner-ups) from the recognised chords.
- Signal gate: below a minimum level (default −50 dBFS, adjustable) nothing is analysed and the
  display says there is too little signal; those stretches are marked "too quiet" in the history.
- Plots signal level and chord certainty over the last 30 s, aligned with the chord timeline.
- Lists every heard chord (time, chord, numeral, duration, max certainty, and the two runner-up
  chords with their certainty) and a 30 s timeline; **Clear** resets
  all of it (and the tuning/key estimates) while the microphone keeps running.

## Run

```sh
npm install
npm run dev          # http://localhost:5173, click "Start microphone"
```

The ONNX models in `public/models/` are generated from the lv-chordia Python package:

```sh
uv run tools/export_models.py
```

## Deploy to GitHub Pages

`.github/workflows/pages.yml` builds and deploys on every push to `main`. One-time setup:
in the repository settings, set **Pages → Build and deployment → Source** to **GitHub Actions**.
The site is then at https://rogerwalt.github.io/live-chords/.

- The ONNX models in `public/models/` must be committed. CI can't export them (that needs PyTorch).
- The ORT WebAssembly files are copied by `npm ci` and are not committed.
- GitHub Pages can't send the COOP/COEP headers needed for multi-threaded inference.
  `public/coi-sw.js` is a small service worker that adds them. The page reloads once on the
  first visit to activate it. If service workers are blocked, the app still runs, single-threaded.

To try a production build locally: `BASE_PATH=/<repo>/ npm run build && npx vite preview`.

## How it works

```
mic ─► AudioWorklet ─(MessagePort)─► Web Worker
                                      ├─ resample to 22.05 kHz
                                      ├─ tuning estimator (spectral peaks, circular mean, starts at A440)
                                      ├─ streaming CQT, 36 bins/octave, re-tuned to the estimate
                                      └─ every ~0.1-0.3 s: last 1-16 s of CQT ─► ChordNet ensemble (onnxruntime-web)
                                                                     ─► HMM/Viterbi decoder ─► chord + posteriors
```

| Python lv-chordia | Here |
|---|---|
| `librosa.hybrid_cqt` (whole file) | `src/dsp/cqt.ts`: streaming, time-domain on a decimated signal pyramid |
| `librosa.estimate_tuning` (whole file, wraps at 1/3 semitone) | `src/dsp/tuning.ts`: running estimate, ±50 cents, starts at 440 Hz |
| 5 × ChordNet (PyTorch) | `public/models/chordnet_s*.onnx`, `src/model/ensemble.ts` (1-5 models selectable) |
| `XHMMDecoder` | `src/model/decoder.ts` (exact port) + per-frame posteriors for confidence |

### Latency

ChordNet is not causal: it normalizes over the whole input and uses a bidirectional LSTM.
Each update re-runs it on a sliding window. The displayed chord lags real time by about **0.9 s**:
- ~0.8 s is the lowest CQT bin (C1) needing half of its 1.6 s analysis window.
- ~0.14 s is reporting a few frames before the newest one, so the network has some right-hand context.

### Analysis window

Default is 4 s with all 5 models (the full lv-chordia ensemble). Go down to 1 s or fewer models
if updates lag on a slow machine. Longer windows give the network more
context and are more accurate. Measured live with 2 models (`npx tsx scripts/window-sweep.ts`):

| window | root + maj/min | exact label | time per update |
|---|---|---|---|
| 1 s | 79% | 75% | 18 ms |
| 2 s | 87% | 84% | 32 ms |
| 3 s | 92% | 89% | 62 ms |
| 4 s | 94% | 91% | 138 ms |
| 8 s | 97% | 90% | 222 ms |

### Key

Each recognised chord adds its tones (root and bass weighted extra) to a 12-bin pitch-class
profile that fades with a ~30 s time constant, so key changes are followed. That profile is
correlated with the 24 Krumhansl-Kessler key profiles. Certainty is a softmax over those
correlations, discounted until a few seconds of chords have been heard. Relative major/minor
keys share the same notes, so they are the usual runner-up.

### Confidence

The model gives per-frame probabilities for the chord parts (triad, bass, 7th/9th/11th/13th).
Restricted to the chord vocabulary and renormalized, these give P(chord | frame). The
confidence shown is the mean of that over the current chord segment (up to its last second).

## Validate against the Python original

```sh
uv run tools/make_reference.py   # synthetic progressions (+25 / -14 cents) and a real track
npm run validate
```

This checks:
- the decoder (identical segments)
- the CQT vs librosa (mean cosine similarity per frame 0.99994)
- ONNX vs PyTorch
- the full offline pipeline (≥ 99.7% frames agree on root + major/minor)
- a live streaming simulation at microphone sample rate, including tuning estimation (within 1 cent on synthetic audio)

Note: inside a sandbox that blocks `~/.local/share/uv`, prefix the `uv` commands with
`UV_PYTHON_INSTALL_DIR=~/.cache/uv-python UV_CACHE_DIR=~/.cache/uv`.

## License

MIT, see [LICENSE](LICENSE). The ChordNet weights and chord vocabularies come from lv-chordia
(MIT), the feature and tuning code is ported from librosa (ISC), and the runtime is
onnxruntime-web (MIT). Their notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
and are copied next to the shipped files (`models/LICENSE`, `ort/LICENSE`). The test track
in `test/fixtures/vibeace` is "Vibe Ace" by Kevin MacLeod (incompetech.com), CC BY 3.0.

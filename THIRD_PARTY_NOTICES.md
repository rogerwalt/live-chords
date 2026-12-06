# Third-party notices

Live Chords is MIT-licensed (see `LICENSE`). It contains or is derived from the components
below. The deployed site (`dist/`) ships the first three, so this file (or
`public/models/LICENSE`, `public/ort/LICENSE`) must go with it.

| Component | What we use | License | Shipped in the app |
|---|---|---|---|
| lv-chordia 1.1.0 (Music X Lab) | ChordNet weights converted to ONNX (`public/models/*.onnx`), chord vocabularies (`vocab.json`), HMM decoder ported to `src/model/decoder.ts` | MIT | yes |
| librosa (librosa development team) | Algorithm of `hybrid_cqt` and `estimate_tuning`, ported to `src/dsp/cqt.ts`, `src/dsp/tuning.ts` | ISC | yes (as ported code) |
| onnxruntime-web (Microsoft) | WebAssembly inference runtime (`public/ort/`, bundled JS) | MIT | yes |
| "Vibe Ace" by Kevin MacLeod (incompetech.com), via librosa's example data | Decoded audio in `test/fixtures/vibeace/` (validation only) | CC BY 3.0 | no |

Build and test tools (Vite, TypeScript, tsx, onnxruntime-node, PyTorch, …) are not
distributed. Their licenses (MIT, Apache-2.0, BSD, ISC, MPL-2.0 for lightningcss) put no
conditions on this project. The Krumhansl-Kessler key profiles in `src/model/key.ts` are
published experimental data, not licensed code.

---

## lv-chordia

https://github.com/music-x-lab/ISMIR2019-Large-Vocabulary-Chord-Recognition

Junyan Jiang, Ke Chen, Wei Li, Gus Xia. *Large-Vocabulary Chord Transcription via Chord
Structure Decomposition.* ISMIR 2019.

```
MIT License

Copyright (c) 2023 Music X Lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## librosa

https://github.com/librosa/librosa

```
ISC License

Copyright (c) 2013--2026, librosa development team.

Permission to use, copy, modify, and/or distribute this software for any
purpose with or without fee is hereby granted, provided that the above
copyright notice and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
```

## ONNX Runtime (onnxruntime-web)

https://github.com/microsoft/onnxruntime. The runtime itself includes further third-party
code, listed in its
[ThirdPartyNotices.txt](https://github.com/microsoft/onnxruntime/blob/main/ThirdPartyNotices.txt).

```
MIT License

Copyright (c) Microsoft Corporation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## "Vibe Ace" (test fixture only)

"Vibe Ace" by Kevin MacLeod (incompetech.com), licensed under Creative Commons: By
Attribution 3.0, https://creativecommons.org/licenses/by/3.0/. Obtained through
`librosa.ex("vibeace")`. `test/fixtures/vibeace/` holds a decoded, resampled copy and
features computed from it. It is not part of the app and can be regenerated with
`uv run tools/make_reference.py`.

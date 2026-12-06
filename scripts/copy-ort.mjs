// Copy onnxruntime-web's WebAssembly runtime into public/ort so the worker can load it
// from a fixed URL (bundlers don't reliably handle ORT's dynamically imported .wasm/.mjs).
import { cpSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";

const dist = new URL("../node_modules/onnxruntime-web/dist/", import.meta.url).pathname;
const out = new URL("../public/ort/", import.meta.url).pathname;
mkdirSync(out, { recursive: true });
for (const f of ["ort-wasm-simd-threaded.wasm", "ort-wasm-simd-threaded.mjs"]) cpSync(dist + f, out + f);
// onnxruntime-web is MIT; its npm package has no LICENSE file, so ship the notice with the runtime
writeFileSync(out + "LICENSE", `onnxruntime-web ${JSON.parse(readFileSync(dist + "../package.json", "utf8")).version}, https://github.com/microsoft/onnxruntime
Third-party code inside the runtime: https://github.com/microsoft/onnxruntime/blob/main/ThirdPartyNotices.txt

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
`);
console.log("copied onnxruntime-web wasm runtime to public/ort");

// AudioWorklet: forwards mono microphone samples in 2048-sample blocks straight to the
// analysis worker over a MessagePort (the main thread never touches audio data).
class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.block = new Float32Array(2048);
    this.fill = 0;
    this.out = null;
    this.port.onmessage = (e) => {
      if (e.data && e.data.port) this.out = e.data.port;
    };
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0 || !this.out) return true;
    const n = input[0].length;
    for (let i = 0; i < n; i++) {
      let v = 0;
      for (let c = 0; c < input.length; c++) v += input[c][i];
      this.block[this.fill++] = v / input.length;
      if (this.fill === this.block.length) {
        this.out.postMessage(this.block, [this.block.buffer]);
        this.block = new Float32Array(2048);
        this.fill = 0;
      }
    }
    return true;
  }
}

registerProcessor("capture", CaptureProcessor);

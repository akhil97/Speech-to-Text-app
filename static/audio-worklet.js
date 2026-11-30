// Downsamples mic audio to 16 kHz mono Int16 and posts ~128 ms chunks to the main thread.
class PCMProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.pos = 0;          // fractional read position in the incoming stream
    this.out = [];
    this.chunk = 2048;     // samples per message (128 ms at 16 kHz)
    this.sumSq = 0;
  }
  process(inputs) {
    const ch = inputs[0][0];
    if (!ch) return true;
    while (this.pos < ch.length) {
      const i = Math.floor(this.pos);
      const s = Math.max(-1, Math.min(1, ch[i]));
      this.sumSq += s * s;
      this.out.push(s < 0 ? s * 0x8000 : s * 0x7fff);
      this.pos += this.ratio;
    }
    this.pos -= ch.length;
    if (this.out.length >= this.chunk) {
      const pcm = Int16Array.from(this.out.splice(0, this.chunk));
      const level = Math.sqrt(this.sumSq / this.chunk);
      this.sumSq = 0;
      this.port.postMessage({ pcm: pcm.buffer, level }, [pcm.buffer]);
    }
    return true;
  }
}
registerProcessor('pcm-processor', PCMProcessor);

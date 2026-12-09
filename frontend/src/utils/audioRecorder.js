/**
 * Browser Audio Recorder that encodes microphone stream directly to uncompressed 16-bit PCM WAV.
 * Guarantees 100% compatibility with backend audio libraries without ffmpeg.
 */
export class WavAudioRecorder {
  constructor() {
    this.audioContext = null;
    this.mediaStream = null;
    this.processor = null;
    this.input = null;
    this.audioChunks = [];
    this.recordingLength = 0;
    this.isRecording = false;
  }

  async start() {
    this.audioChunks = [];
    this.recordingLength = 0;

    // Use 24kHz or 16kHz sample rate for high-quality speech
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    this.audioContext = new AudioContextClass({ sampleRate: 24000 });

    this.mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        sampleRate: 24000,
      },
    });

    this.input = this.audioContext.createMediaStreamSource(this.mediaStream);
    // Buffer size 4096, 1 input channel, 1 output channel
    this.processor = this.audioContext.createScriptProcessor(4096, 1, 1);

    this.processor.onaudioprocess = (e) => {
      if (!this.isRecording) return;
      const channelData = e.inputBuffer.getChannelData(0);
      this.audioChunks.push(new Float32Array(channelData));
      this.recordingLength += channelData.length;
    };

    this.input.connect(this.processor);
    this.processor.connect(this.audioContext.destination);
    this.isRecording = true;
  }

  stop() {
    return new Promise((resolve) => {
      this.isRecording = false;

      if (this.mediaStream) {
        this.mediaStream.getTracks().forEach((track) => track.stop());
      }
      if (this.processor) {
        this.processor.disconnect();
      }
      if (this.input) {
        this.input.disconnect();
      }

      // Merge Float32 chunks into single buffer
      const merged = new Float32Array(this.recordingLength);
      let offset = 0;
      for (let i = 0; i < this.audioChunks.length; i++) {
        merged.set(this.audioChunks[i], offset);
        offset += this.audioChunks[i].length;
      }

      // Encode to 16-bit PCM WAV
      const sampleRate = this.audioContext.sampleRate || 24000;
      const wavBlob = this.encodeWAV(merged, sampleRate);

      if (this.audioContext && this.audioContext.state !== 'closed') {
        this.audioContext.close();
      }

      resolve(wavBlob);
    });
  }

  encodeWAV(samples, sampleRate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);

    const writeString = (view, offset, string) => {
      for (let i = 0; i < string.length; i++) {
        view.setUint8(offset + i, string.charCodeAt(i));
      }
    };

    // RIFF chunk descriptor
    writeString(view, 0, 'RIFF');
    view.setUint32(4, 36 + samples.length * 2, true);
    writeString(view, 8, 'WAVE');

    // FMT sub-chunk
    writeString(view, 12, 'fmt ');
    view.setUint32(16, 16, true); // Subchunk1Size (16 for PCM)
    view.setUint16(20, 1, true); // AudioFormat (1 for PCM)
    view.setUint16(22, 1, true); // NumChannels (1 = Mono)
    view.setUint32(24, sampleRate, true); // SampleRate
    view.setUint32(28, sampleRate * 2, true); // ByteRate (SampleRate * NumChannels * BitsPerSample/8)
    view.setUint16(32, 2, true); // BlockAlign (NumChannels * BitsPerSample/8)
    view.setUint16(34, 16, true); // BitsPerSample (16 bits)

    // Data sub-chunk
    writeString(view, 36, 'data');
    view.setUint32(40, samples.length * 2, true);

    // Write PCM 16-bit samples
    let index = 44;
    for (let i = 0; i < samples.length; i++) {
      let s = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(index, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      index += 2;
    }

    return new Blob([view], { type: 'audio/wav' });
  }
}

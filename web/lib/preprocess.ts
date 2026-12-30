/**
 * Prepares audio exactly as in training (data/audio.py and models/inference.py), so that a clip
 * gets the same score here as in Python. tests/test_web_parity.py checks that they agree.
 */

export const MIN_SECONDS = 0.5;
const SILENCE_RMS = 1e-4;

export type Window = { samples: Float32Array; start: number; seconds: number };

/** Average of the channels. */
export function mixToMono(channels: Float32Array[]): Float32Array {
  if (channels.length === 1) return channels[0];
  const mono = new Float32Array(channels[0].length);
  for (let i = 0; i < mono.length; i++) {
    let sum = 0;
    for (const channel of channels) sum += channel[i];
    mono[i] = sum / channels.length;
  }
  return mono;
}

const gcd = (a: number, b: number): number => (b ? gcd(b, a % b) : a);

/** torchaudio.functional.resample with its default settings (windowed sinc, Hann, width 6). */
export function resample(wave: Float32Array, from: number, to: number): Float32Array {
  if (from === to) return wave;
  const divisor = gcd(from, to);
  const orig = from / divisor;
  const next = to / divisor;
  const lowpassWidth = 6;
  const base = Math.min(orig, next) * 0.99;
  const width = Math.ceil((lowpassWidth * orig) / base);
  const size = 2 * width + orig;

  const kernels: Float32Array[] = [];
  for (let phase = 0; phase < next; phase++) {
    const kernel = new Float32Array(size);
    for (let k = 0; k < size; k++) {
      const raw = (-phase / next + (k - width) / orig) * base;
      const t = Math.min(lowpassWidth, Math.max(-lowpassWidth, raw));
      const hann = Math.cos((t * Math.PI) / lowpassWidth / 2) ** 2;
      const sinc = t === 0 ? 1 : Math.sin(t * Math.PI) / (t * Math.PI);
      kernel[k] = (sinc * hann * base) / orig;
    }
    kernels.push(kernel);
  }

  const out = new Float32Array(Math.ceil((next * wave.length) / orig));
  for (let i = 0; i < out.length; i++) {
    const kernel = kernels[i % next];
    const offset = Math.floor(i / next) * orig - width;
    const first = Math.max(0, -offset);
    const last = Math.min(size, wave.length - offset);
    let sum = 0;
    for (let k = first; k < last; k++) sum += wave[offset + k] * kernel[k];
    out[i] = sum;
  }
  return out;
}

export type Problem = "short" | "silent";

export function findProblem(wave: Float32Array, rate: number): Problem | null {
  if (wave.length < MIN_SECONDS * rate) return "short";
  let energy = 0;
  for (const sample of wave) energy += sample * sample;
  return Math.sqrt(energy / wave.length) < SILENCE_RMS ? "silent" : null;
}

/** Cuts a clip into windows of `length` samples. A short one is repeated until it is full. */
export function cutWindows(wave: Float32Array, length: number, rate: number): Window[] {
  const windows: Window[] = [];
  for (let start = 0; start < wave.length; start += length) {
    const part = wave.subarray(start, start + length);
    // A short tail would be mostly repetition; drop it when there is other audio.
    if (start > 0 && part.length < Math.floor(length / 4)) break;
    const samples = new Float32Array(length);
    for (let i = 0; i < length; i += part.length) {
      samples.set(part.subarray(0, Math.min(part.length, length - i)), i);
    }
    windows.push({ samples, start: start / rate, seconds: part.length / rate });
  }
  return windows;
}

/**
 * The sample rate written in the file. Browsers convert audio to the rate you ask for with a
 * method of their own, so we ask for the file's own rate and do the conversion ourselves.
 */
export function fileSampleRate(bytes: Uint8Array): number | null {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const text = (at: number, length = 4) => String.fromCharCode(...bytes.subarray(at, at + length));
  if (text(0) === "RIFF" && text(8) === "WAVE") {
    for (let at = 12; at + 16 <= bytes.length; ) {
      if (text(at) === "fmt ") return view.getUint32(at + 12, true);
      const size = view.getUint32(at + 4, true);
      at += 8 + size + (size % 2);
    }
    return null;
  }
  if (text(4) === "ftyp") {
    for (let at = 8; at + 32 <= bytes.length; at++) {
      // "mp4a", then 24 bytes of other fields, then the rate.
      if (bytes[at] === 0x6d && text(at) === "mp4a") {
        const rate = view.getUint16(at + 28);
        if (rate >= 8000) return rate;
      }
    }
    return null;
  }
  if (view.byteLength > 4 && view.getUint32(0) === 0x1a45dfa3) return 48000; // WebM: always Opus here
  let at = 0;
  if (text(0, 3) === "ID3") {
    at = 10 + ((bytes[6] << 21) | (bytes[7] << 14) | (bytes[8] << 7) | bytes[9]);
  }
  for (; at + 4 <= bytes.length; at++) {
    if (bytes[at] !== 0xff || (bytes[at + 1] & 0xe0) !== 0xe0) continue;
    const version = (bytes[at + 1] >> 3) & 3;
    const layer = (bytes[at + 1] >> 1) & 3;
    const index = (bytes[at + 2] >> 2) & 3;
    if (version === 1 || layer === 0 || index === 3) continue;
    return [44100, 48000, 32000][index] / (version === 3 ? 1 : version === 2 ? 2 : 4);
  }
  return null;
}

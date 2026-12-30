import { FriendlyError } from "./api";
import { MAX_BYTES, MAX_SECONDS, UPLOAD_LIMIT } from "./limits";

export const ACCEPT = ".wav,.mp3,.m4a,.webm,audio/wav,audio/mpeg,audio/mp4,audio/webm";
const EXTENSIONS = /\.(wav|mp3|m4a|webm)$/i;
const BARS = 96;

export type Clip = {
  file: File;
  /** What is sent: the file itself, or a smaller copy if it is big. */
  upload: File;
  url: string;
  /** Null when this browser can't decode the format; the server may still read it. */
  seconds: number | null;
  peaks: number[] | null;
};

export async function loadClip(file: File): Promise<Clip> {
  if (!EXTENSIONS.test(file.name)) {
    throw new FriendlyError("That file type isn't supported. Please use WAV, MP3, M4A or WebM.");
  }
  if (file.size === 0) throw new FriendlyError("That file is empty.");
  if (file.size > MAX_BYTES) {
    throw new FriendlyError(`That file is too big. The limit is ${MAX_BYTES / 1024 / 1024} MB.`);
  }
  const audio = await decode(file);
  if (audio && audio.duration > MAX_SECONDS + 1) {
    throw new FriendlyError(
      `That clip is ${Math.round(audio.duration)} seconds long. Trim it to ${MAX_SECONDS} seconds or less.`,
    );
  }
  let upload = file;
  if (file.size > UPLOAD_LIMIT) {
    if (!audio) throw new FriendlyError("That file is too big. Please use one under 4 MB.");
    upload = toWav(audio);
  }
  return {
    file,
    upload,
    url: URL.createObjectURL(file),
    seconds: audio?.duration ?? null,
    peaks: audio ? peaksOf(audio.getChannelData(0)) : null,
  };
}

async function decode(file: File): Promise<AudioBuffer | null> {
  // An offline context decodes without asking for the speakers.
  const context = new OfflineAudioContext(1, 1, 16000);
  try {
    return await context.decodeAudioData(await file.arrayBuffer());
  } catch {
    return null;
  }
}

/** 16 kHz mono, 16 bit: the detector uses no more than that. 20 seconds take 0.6 MB. */
function toWav(audio: AudioBuffer): File {
  const channels = Array.from({ length: audio.numberOfChannels }, (_, c) => audio.getChannelData(c));
  const view = new DataView(new ArrayBuffer(44 + audio.length * 2));
  const text = (at: number, value: string) =>
    [...value].forEach((char, i) => view.setUint8(at + i, char.charCodeAt(0)));
  text(0, "RIFF");
  view.setUint32(4, 36 + audio.length * 2, true);
  text(8, "WAVEfmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, audio.sampleRate, true);
  view.setUint32(28, audio.sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  text(36, "data");
  view.setUint32(40, audio.length * 2, true);
  for (let i = 0; i < audio.length; i++) {
    const sample = channels.reduce((sum, channel) => sum + channel[i], 0) / channels.length;
    view.setInt16(44 + i * 2, Math.round(Math.max(-1, Math.min(1, sample)) * 32767), true);
  }
  return new File([view.buffer as ArrayBuffer], "clip.wav", { type: "audio/wav" });
}

/** Loudest sample in each bar, scaled so that the loudest bar is 1. */
function peaksOf(samples: Float32Array): number[] {
  const size = samples.length / BARS;
  const peaks = Array.from({ length: BARS }, (_, bar) => {
    let peak = 0;
    const end = Math.floor((bar + 1) * size);
    for (let i = Math.floor(bar * size); i < end; i++) peak = Math.max(peak, Math.abs(samples[i]));
    return peak;
  });
  const top = Math.max(...peaks);
  return top > 0 ? peaks.map((p) => p / top) : peaks;
}

export type Recording = {
  /** Loudness from 0 to 1, for the live meter. */
  level: () => number;
  stop: () => void;
  /** Resolves when recording stops, by hand or at the time limit. */
  done: Promise<File>;
};

export async function startRecording(): Promise<Recording> {
  if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
    throw new FriendlyError("This browser can't record audio here. Upload a file instead.");
  }
  let stream: MediaStream;
  try {
    // Call clean-up filters change the voice, which would change the verdict.
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
  } catch (error) {
    const name = error instanceof DOMException ? error.name : "";
    if (name === "NotAllowedError") {
      throw new FriendlyError(
        "Microphone access is blocked. Allow it in your browser's site settings, then try again.",
      );
    }
    if (name === "NotFoundError") {
      throw new FriendlyError("No microphone found. Plug one in, or upload a file instead.");
    }
    throw new FriendlyError("Couldn't start the microphone. Another app may be using it.");
  }

  // Safari before 18.4 records MP4 only.
  const type = ["audio/webm;codecs=opus", "audio/mp4"].find((t) => MediaRecorder.isTypeSupported(t));
  const recorder = new MediaRecorder(stream, type ? { mimeType: type } : undefined);
  const context = new AudioContext();
  const analyser = context.createAnalyser();
  analyser.fftSize = 1024;
  context.createMediaStreamSource(stream).connect(analyser);
  const samples = new Float32Array(analyser.fftSize);

  const stop = () => {
    if (recorder.state !== "inactive") recorder.stop();
  };
  const timer = setTimeout(stop, MAX_SECONDS * 1000);
  const parts: Blob[] = [];
  const done = new Promise<File>((resolve) => {
    recorder.ondataavailable = (event) => parts.push(event.data);
    recorder.onstop = () => {
      clearTimeout(timer);
      stream.getTracks().forEach((track) => track.stop());
      void context.close();
      const extension = recorder.mimeType.includes("mp4") ? "m4a" : "webm";
      resolve(new File(parts, `recording.${extension}`, { type: recorder.mimeType }));
    };
  });
  recorder.start();

  return {
    stop,
    done,
    level: () => {
      analyser.getFloatTimeDomainData(samples);
      const rms = Math.sqrt(samples.reduce((sum, s) => sum + s * s, 0) / samples.length);
      return Math.min(1, rms * 5);
    },
  };
}

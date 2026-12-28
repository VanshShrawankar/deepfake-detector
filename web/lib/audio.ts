import { FriendlyError, MAX_BYTES, MAX_SECONDS } from "./api";

export const ACCEPT = ".wav,.mp3,.m4a,.webm,audio/wav,audio/mpeg,audio/mp4,audio/webm";
const EXTENSIONS = /\.(wav|mp3|m4a|webm)$/i;
const BARS = 96;

export type Clip = {
  file: File;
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
  return {
    file,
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

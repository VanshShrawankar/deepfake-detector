import { useSyncExternalStore } from "react";

/** What this browser is missing, or null if the detector can run. */
export function missing(): "browser" | null {
  const ok =
    typeof Worker !== "undefined" &&
    typeof WebAssembly !== "undefined" &&
    typeof OfflineAudioContext !== "undefined" &&
    typeof crypto !== "undefined";
  return ok ? null : "browser";
}

const canRecord = () => typeof MediaRecorder !== "undefined" && !!navigator.mediaDevices?.getUserMedia;
const never = () => () => {};

/** Both assume the best until the page is running in the browser. */
export const useSupported = () => useSyncExternalStore(never, () => missing() === null, () => true);
export const useCanRecord = () => useSyncExternalStore(never, canRecord, () => true);

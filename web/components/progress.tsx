import type { Status } from "@/lib/detector";

const megabytes = (bytes: number) => Math.round(bytes / 1e6);

/** What the detector is doing: downloading itself, starting up, or listening to the clip. */
export function Progress({ status }: { status: Status }) {
  const downloading = status.step === "download";
  const share = downloading
    ? status.loaded / status.total
    : status.step === "checking"
      ? status.done / status.total
      : null;
  const label = downloading
    ? `Downloading the detector: ${megabytes(status.loaded)} of ${megabytes(status.total)} MB`
    : status.step === "checking"
      ? status.total === 1
        ? "Listening to your clip…"
        : `Listening to piece ${status.done + 1} of ${status.total}…`
      : status.step === "starting"
        ? "Starting the detector…"
        : "Getting ready…";
  return (
    <div>
      <p className="mb-2 font-mono text-sm">{label}</p>
      <div
        role="progressbar"
        aria-label={downloading ? "Downloading the detector" : "Checking your clip"}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={share === null ? undefined : Math.round(share * 100)}
        className="h-1.5 overflow-hidden rounded-full bg-line"
      >
        <div
          className="h-full origin-left rounded-full bg-accent transition-transform duration-200"
          style={{ transform: `scaleX(${share ?? 0})` }}
        />
      </div>
      {downloading && (
        <p className="mt-2 text-sm text-muted">Only needed once. Your browser keeps it for next time.</p>
      )}
    </div>
  );
}

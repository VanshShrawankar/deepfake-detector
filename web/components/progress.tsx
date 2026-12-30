import type { Status } from "@/lib/detector";

const megabytes = (bytes: number) => Math.round(bytes / 1e6);

/** What the detector is doing: downloading itself, starting up, or listening to the clip. */
export function Progress({ status }: { status: Status }) {
  if (status.step === "idle") return <p className="text-muted">Getting ready…</p>;
  if (status.step === "starting") return <p className="text-muted">Starting the detector…</p>;
  const downloading = status.step === "download";
  const share = downloading ? status.loaded / status.total : status.done / status.total;
  const label = downloading
    ? `Downloading the detector: ${megabytes(status.loaded)} of ${megabytes(status.total)} MB`
    : status.total === 1
      ? "Listening to your clip…"
      : `Listening to piece ${status.done + 1} of ${status.total}…`;
  return (
    <div>
      <p className="mb-2 text-muted tabular-nums">{label}</p>
      <div
        role="progressbar"
        aria-label={downloading ? "Downloading the detector" : "Checking your clip"}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(share * 100)}
        className="h-2 overflow-hidden rounded-full bg-line"
      >
        <div className="h-full rounded-full bg-real" style={{ width: `${share * 100}%` }} />
      </div>
      {downloading && (
        <p className="mt-2 text-sm text-muted">
          Only needed once. Your browser keeps it for next time.
        </p>
      )}
    </div>
  );
}

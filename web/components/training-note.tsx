/** Holds version 3's place in a chart until its results exist. */
export function TrainingNote() {
  return (
    <p className="mt-6 flex items-center gap-2.5 text-sm text-muted">
      <span className="size-2.5 rounded-full border border-dashed border-v3" aria-hidden="true" />
      Shown: version 2. Version 3 is training, and its bars will appear here.
    </p>
  );
}

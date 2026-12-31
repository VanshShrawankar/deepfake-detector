export type Problem = { message: string; retry?: () => void };

export function ErrorBox({ problem }: { problem: Problem }) {
  return (
    <div role="alert" className="mt-5 flex flex-wrap items-center gap-x-5 gap-y-3 rounded-control border border-fake bg-fake/5 px-5 py-4">
      <svg viewBox="0 0 24 24" className="size-6 shrink-0 text-fake" fill="none" stroke="currentColor" strokeWidth="2"
        strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
        <path d="M12 4 22 20H2zM12 10.5v3.5M12 17v.01" />
      </svg>
      <p className="min-w-0 flex-1 basis-56">{problem.message}</p>
      {problem.retry && (
        <button type="button" onClick={problem.retry} className="btn min-h-11 py-2 text-sm">
          Try again
        </button>
      )}
    </div>
  );
}

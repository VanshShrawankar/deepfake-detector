import { connected, reply, upstream } from "@/lib/upstream";

export const dynamic = "force-dynamic";
export const maxDuration = 30;

/** Also wakes a sleeping API early. */
export async function GET(request: Request) {
  if (!connected()) return reply({ connected: false, mock: false });
  try {
    const response = await upstream("/health", { signal: request.signal });
    const body = response.ok ? await response.json() : null;
    return reply({ connected: true, mock: body?.mock === true });
  } catch {
    return reply({ connected: true, mock: false });
  }
}

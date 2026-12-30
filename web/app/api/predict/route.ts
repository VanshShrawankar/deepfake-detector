import { UPLOAD_LIMIT } from "@/lib/limits";
import { connected, reply, upstream } from "@/lib/upstream";

export const dynamic = "force-dynamic";
export const maxDuration = 180; // a sleeping API can take a while to start

export async function POST(request: Request) {
  if (request.headers.get("sec-fetch-site") === "cross-site") {
    return reply({ detail: "Please use the detector on this site." }, 403);
  }
  if (!connected()) return reply({ detail: "The detector isn't connected to this site yet." }, 503);
  if (Number(request.headers.get("content-length")) > UPLOAD_LIMIT + 64 * 1024) {
    return reply({ detail: "That file is too big." }, 413);
  }
  let response: Response;
  let body: unknown = null;
  try {
    response = await upstream("/predict", {
      method: "POST",
      headers: { "Content-Type": request.headers.get("content-type") ?? "" },
      body: await request.arrayBuffer(),
      signal: request.signal,
    });
    body = await response.json().catch(() => null);
  } catch (error) {
    console.error("The API could not be reached:", error instanceof Error ? error.message : error);
    return reply({ detail: "Couldn't reach the detector. Please try again in a minute." }, 502);
  }
  // Only the API answers with JSON. Anything else is its host: asleep, starting or refusing us.
  if (body === null || typeof body !== "object" || !("detail" in body || "verdict" in body)) {
    console.error(`The API's host answered ${response.status} without a result`);
    return reply({ detail: "The detector is still waking up. Please try again in a minute." }, 503);
  }
  return reply(body, response.status);
}

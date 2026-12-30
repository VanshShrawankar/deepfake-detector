import "server-only";

/**
 * The site's own server passes clips on to the detector API. That way the API can stay
 * private: its access token lives on the server and never reaches the browser.
 */
const base = () => (process.env.API_URL ?? "").trim().replace(/\/+$/, "");

export const connected = () => base() !== "";

export function upstream(path: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers);
  const token = process.env.API_TOKEN?.trim();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  return fetch(base() + path, { ...init, headers, cache: "no-store", redirect: "manual" });
}

export function reply(body: unknown, status = 200): Response {
  return Response.json(body, { status, headers: { "Cache-Control": "no-store" } });
}

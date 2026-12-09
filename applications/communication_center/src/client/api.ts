/** Requests to the trusted backend.
 *
 *  The session itself is an HttpOnly cookie this script cannot read. Because cookies are shared by every port of 127.0.0.1, the server
 *  also requires a per-session proof kept in this page's own origin-scoped storage. */
import { ApiError, markerHeader, queryString, type Query } from "../../../tools/web/src/api.js";

export { ApiError };

const SLUG = "communication_center";
const PROOF = "slai-cc-proof";
let proof = "";
try { proof = window.sessionStorage.getItem(PROOF) ?? ""; } catch { proof = ""; }

let onSessionEnd: () => void = () => undefined;
export function whenSessionEnds(handler: () => void): void { onSessionEnd = handler; }

export function setProof(value: string): void {
  proof = value;
  try { if (value) window.sessionStorage.setItem(PROOF, value); else window.sessionStorage.removeItem(PROOF); } catch { /* kept in memory only */ }
}

interface Envelope<T> { ok: boolean; data?: T; error?: { code?: string; message?: string; hint?: string } }

async function send(method: string, path: string, body?: unknown, query?: Query): Promise<Response> {
  const headers: Record<string, string> = { Accept: "application/json", [markerHeader(SLUG)]: "1" };
  if (proof) headers["X-SLAI-CC-Proof"] = proof;
  const init: RequestInit = { method, headers, credentials: "same-origin", cache: "no-store" };
  if (body !== undefined) { headers["Content-Type"] = "application/json"; init.body = JSON.stringify(body); }
  try {
    return await fetch(`/api${path}${queryString(query)}`, init);
  } catch {
    throw new ApiError(0, "offline", "Can't reach the local server.", "Check that the application is still running.");
  }
}

async function failure(response: Response): Promise<never> {
  let parsed: Envelope<unknown> | null = null;
  try { parsed = (await response.json()) as Envelope<unknown>; } catch { parsed = null; }
  const code = parsed?.error?.code ?? "http_error";
  if (code === "session_expired") { setProof(""); onSessionEnd(); }
  throw new ApiError(response.status, code, parsed?.error?.message ?? `The server answered ${response.status}.`, parsed?.error?.hint);
}

async function data<T>(response: Response): Promise<T> {
  if (!response.ok) return failure(response);
  return ((await response.json()) as Envelope<T>).data as T;
}

export const get = async <T>(path: string, query?: Query): Promise<T> => data<T>(await send("GET", path, undefined, query));
export const post = async <T>(path: string, body: unknown = {}): Promise<T> => data<T>(await send("POST", path, body));

/** A file the server produced for this session (an SLDC export). */
export async function download(path: string, body: unknown): Promise<{ blob: Blob; records: number }> {
  const response = await send("POST", path, body);
  if (!response.ok) return failure(response);
  return { blob: await response.blob(), records: Number(response.headers.get("X-SLAI-Records") ?? "0") };
}

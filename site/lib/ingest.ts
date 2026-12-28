import { createHash, timingSafeEqual } from "node:crypto";
import { snapshotSchema, type Snapshot } from "./snapshot";

export const MAX_BODY_BYTES = 1_000_000;

const digest = (value: string) => createHash("sha256").update(value).digest();

/** Constant-time bearer check. Hashing first gives equal lengths, so the token's length does not leak either. */
export function isAuthorized(header: string | null, token: string | undefined): boolean {
  if (!token) return false; // No token configured: refuse everything.
  const given = header?.match(/^Bearer (.+)$/i)?.[1];
  if (!given) return false;
  return timingSafeEqual(digest(given), digest(token));
}

/** Reads the body, giving up as soon as it passes the limit. Content-Length alone cannot be trusted. */
async function readLimited(request: Request, limit: number): Promise<string | null> {
  if (Number(request.headers.get("content-length") ?? 0) > limit) return null;
  if (!request.body) return "";
  const reader = request.body.getReader();
  const chunks: Uint8Array[] = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    size += value.byteLength;
    if (size > limit) {
      await reader.cancel();
      return null;
    }
    chunks.push(value);
  }
  return Buffer.concat(chunks).toString("utf8");
}

const reply = (status: number, body: object) =>
  Response.json(body, { status, headers: { "Cache-Control": "no-store" } });

export async function handleIngest(
  request: Request,
  deps: { token: string | undefined; save: (snapshot: Snapshot) => Promise<void> },
): Promise<Response> {
  if (!isAuthorized(request.headers.get("authorization"), deps.token)) {
    return reply(401, { error: "bad token" });
  }

  const body = await readLimited(request, MAX_BODY_BYTES);
  if (body === null) return reply(413, { error: "body is larger than 1 MB" });

  let json: unknown;
  try {
    json = JSON.parse(body);
  } catch {
    return reply(422, { error: "body is not valid JSON" });
  }

  const parsed = snapshotSchema.safeParse(json);
  if (!parsed.success) {
    const issues = parsed.error.issues.slice(0, 10).map((i) => `${i.path.join(".") || "(root)"}: ${i.message}`);
    return reply(422, { error: "wrong shape", issues });
  }

  try {
    await deps.save(parsed.data);
  } catch (error) {
    console.error("ingest: could not store the snapshot", error);
    return reply(503, { error: "storage unavailable" });
  }
  return reply(200, { ok: true });
}

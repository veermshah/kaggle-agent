import { mkdir, readFile, rename, writeFile } from "node:fs/promises";
import path from "node:path";
import { get, put } from "@vercel/blob";
import { snapshotSchema, type Snapshot } from "./snapshot";

const BLOB_PATH = "live.json";
const LOCAL_FILE = path.join(process.cwd(), ".data", "live.json");

/** A store connected in the Vercel dashboard sets BLOB_STORE_ID (short-lived OIDC auth) or a read-write token. */
function usesBlob(): boolean {
  if (process.env.BLOB_READ_WRITE_TOKEN || process.env.BLOB_STORE_ID) return true;
  if (process.env.VERCEL) throw new Error("No Blob store is connected to this Vercel project.");
  return false;
}

async function readRaw(): Promise<string | null> {
  if (usesBlob()) {
    // useCache: false reads from origin. The blob's own CDN copy can lag an overwrite by up to a minute.
    const result = await get(BLOB_PATH, { access: "private", useCache: false });
    return result?.statusCode === 200 ? new Response(result.stream).text() : null;
  }
  try {
    return await readFile(LOCAL_FILE, "utf8");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return null;
    throw error;
  }
}

export async function saveSnapshot(snapshot: Snapshot): Promise<void> {
  const body = JSON.stringify(snapshot);
  if (usesBlob()) {
    await put(BLOB_PATH, body, {
      access: "private",
      allowOverwrite: true,
      contentType: "application/json",
      cacheControlMaxAge: 60, // The minimum. Reads bypass the cache anyway.
    });
  } else {
    await mkdir(path.dirname(LOCAL_FILE), { recursive: true });
    await writeFile(`${LOCAL_FILE}.tmp`, body);
    await rename(`${LOCAL_FILE}.tmp`, LOCAL_FILE);
  }
}

/** The latest snapshot, or null when there is none. Throws when storage is unreachable. */
export async function readSnapshot(): Promise<Snapshot | null> {
  const raw = await readRaw();
  if (raw === null) return null;
  // Validate again on the way out: the schema may have changed since this was stored.
  const parsed = snapshotSchema.safeParse(JSON.parse(raw));
  if (!parsed.success) {
    console.error("store: the stored snapshot no longer matches the contract", parsed.error.issues.slice(0, 5));
    return null;
  }
  return parsed.data;
}

import { readSnapshot } from "@/lib/store";

export const dynamic = "force-dynamic";

export async function GET() {
  try {
    const snapshot = await readSnapshot();
    if (!snapshot) {
      return Response.json({ error: "no snapshot yet" }, { status: 404, headers: { "Cache-Control": "no-store" } });
    }
    return Response.json(snapshot, {
      headers: {
        "Cache-Control": "public, s-maxage=10, stale-while-revalidate=30",
        // Together with the CDN's Age header, lets a browser with a wrong clock work out the real time.
        "X-Served-At": String(Date.now()),
      },
    });
  } catch (error) {
    console.error("live: could not read the snapshot", error);
    return Response.json({ error: "storage unavailable" }, { status: 503, headers: { "Cache-Control": "no-store" } });
  }
}

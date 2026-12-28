"use client";

import { useEffect, useState } from "react";
import type { Snapshot } from "@/lib/snapshot";
import { syncClock } from "./clock";

const POLL_MS = 10_000;

/** Polls /api/live about every 10 s while the tab is visible, and straight away when it becomes visible. */
export function useLive(initial: Snapshot | null, serverNow: number) {
  const [snapshot, setSnapshot] = useState(initial);
  const [unreachable, setUnreachable] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    let busy = false;

    async function poll() {
      clearTimeout(timer);
      if (document.hidden || busy) return;
      busy = true;
      try {
        // no-store skips the browser's cache only. Vercel's CDN ignores it and still answers from its 10 s copy.
        const response = await fetch("/api/live", { cache: "no-store", signal: controller.signal });
        if (response.ok) {
          const served = Number(response.headers.get("x-served-at"));
          if (served) syncClock(served + Number(response.headers.get("age") ?? 0) * 1000);
          const next = (await response.json()) as Snapshot;
          // CDN regions can be a few seconds apart; never step back in time.
          setSnapshot((old) =>
            old && Date.parse(old.generated_at) >= Date.parse(next.generated_at) ? old : next,
          );
        } else {
          await response.body?.cancel(); // An unread body would hold the connection open.
        }
        setUnreachable(!response.ok && response.status !== 404);
      } catch {
        if (!controller.signal.aborted) setUnreachable(true);
      } finally {
        busy = false;
        if (!controller.signal.aborted && !document.hidden) timer = setTimeout(poll, POLL_MS);
      }
    }

    // The page arrives with fresh data, so the first poll can wait, unless this device's clock (or a page restored
    // from cache) disagrees with the server's. Then ask at once, or a live agent would look offline.
    const fresh = initial && Math.abs(Date.now() - serverNow) < 30_000;
    timer = setTimeout(poll, fresh ? POLL_MS : 0);
    document.addEventListener("visibilitychange", poll);
    return () => {
      controller.abort();
      clearTimeout(timer);
      document.removeEventListener("visibilitychange", poll);
    };
    // Only the values the page was first rendered with matter here.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return { snapshot, unreachable };
}

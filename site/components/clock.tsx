"use client";

import { createContext, useContext, useSyncExternalStore, type ReactNode } from "react";
import { formatDateTime, timeAgo } from "@/lib/format";

/**
 * One shared one-second clock. Components subscribe to a value derived from it, so a "3 min ago" label
 * re-renders once a minute and only the running stopwatch re-renders every second.
 */
let offset = 0;
let current = 0;
let timer: ReturnType<typeof setInterval> | undefined;
const listeners = new Set<() => void>();

const read = () => (current ||= Date.now() + offset);

function tick() {
  current = Date.now() + offset;
  for (const listener of listeners) listener();
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  timer ??= setInterval(tick, 1000);
  return () => {
    listeners.delete(listener);
    if (!listeners.size) {
      clearInterval(timer);
      timer = undefined;
      current = 0;
    }
  };
}

/** Corrects for a visitor's clock being wrong. Small differences are network delay, so they are ignored. */
export function syncClock(serverNow: number) {
  const difference = serverNow - Date.now();
  offset = Math.abs(difference) > 30_000 ? difference : 0;
  tick();
}

const ServerNow = createContext(0);

export function ClockProvider({ serverNow, children }: { serverNow: number; children: ReactNode }) {
  return <ServerNow.Provider value={serverNow}>{children}</ServerNow.Provider>;
}

/** Re-renders only when `derive(now)` changes. It must return a primitive. */
export function useClock<T extends string | number | boolean | null>(derive: (now: number) => T): T {
  const serverNow = useContext(ServerNow);
  return useSyncExternalStore(
    subscribe,
    () => derive(read()),
    () => derive(serverNow),
  );
}

const never = () => () => {};

/** The visitor's time zone. UTC on the server and during hydration, so the markup matches. */
export function useTimeZone(): string {
  return useSyncExternalStore(
    never,
    () => Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC",
    () => "UTC",
  );
}

export function TimeAgo({ at }: { at: string }) {
  const label = useClock((now) => timeAgo(at, now));
  const timeZone = useTimeZone();
  return (
    <time dateTime={at} title={formatDateTime(at, timeZone)}>
      {label}
    </time>
  );
}

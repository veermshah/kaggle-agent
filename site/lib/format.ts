import type { Direction } from "./snapshot";

const integer = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });

export const formatInt = (n: number) => integer.format(n);

/** Competition scores differ in the 4th or 5th decimal, so keep those; large scores need fewer. */
export function scoreDigits(value: number): number {
  const size = Math.abs(value);
  if (size < 10) return 5;
  if (size < 1000) return 3;
  return 1;
}

export function formatScore(value: number | null | undefined, digits?: number): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "–";
  const d = digits ?? scoreDigits(value);
  return value.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
}

export function isBetter(a: number, b: number, direction: Direction): boolean {
  return direction === "maximize" ? a > b : a < b;
}

/** "42 s", "3 min 30 s", "2 h 5 min": for lengths of time in prose and tables. */
export function formatDuration(seconds: number | null): string {
  if (seconds === null || !Number.isFinite(seconds) || seconds < 0) return "–";
  if (seconds < 1) return "under 1 s";
  const s = Math.round(seconds);
  if (s < 60) return `${s} s`;
  if (s < 3600) return s % 60 ? `${Math.floor(s / 60)} min ${s % 60} s` : `${s / 60} min`;
  const minutes = Math.round(s / 60);
  return minutes % 60 ? `${Math.floor(minutes / 60)} h ${minutes % 60} min` : `${minutes / 60} h`;
}

/** "0:42", "12:04", "1:02:04": a running stopwatch. */
export function formatClock(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const two = (n: number) => String(n).padStart(2, "0");
  const h = Math.floor(s / 3600);
  return h ? `${h}:${two(Math.floor((s % 3600) / 60))}:${two(s % 60)}` : `${Math.floor(s / 60)}:${two(s % 60)}`;
}

const plural = (n: number, unit: string) => `${n} ${unit}${n === 1 ? "" : "s"}`;

/** The largest sensible unit, rounded down: "45 s", "3 min", "5 hours", "2 days". */
export function formatSpan(ms: number): string {
  const s = Math.max(0, Math.floor(ms / 1000));
  if (s < 60) return `${s} s`;
  if (s < 3600) return `${Math.floor(s / 60)} min`;
  if (s < 86400) return plural(Math.floor(s / 3600), "hour");
  return plural(Math.floor(s / 86400), "day");
}

export function timeAgo(iso: string, now: number): string {
  const ms = now - Date.parse(iso);
  return ms < 5000 ? "just now" : `${formatSpan(ms)} ago`;
}

export function ordinal(n: number): string {
  const tail = n % 100;
  const suffix = tail >= 11 && tail <= 13 ? "th" : ({ 1: "st", 2: "nd", 3: "rd" } as Record<number, string>)[n % 10] ?? "th";
  return `${formatInt(n)}${suffix}`;
}

/** Rank 210 of 2,671 is "top 8%". Rounded up so it never flatters. */
export function topPercent(rank: number | null, teams: number | null): number | null {
  if (!rank || !teams || rank > teams) return null;
  return Math.max(1, Math.ceil((rank / teams) * 100));
}

export function formatDate(iso: string, timeZone: string): string {
  return new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "short", timeZone }).format(new Date(iso));
}

export function formatDateTime(iso: string, timeZone: string): string {
  return new Intl.DateTimeFormat("en-GB", {
    day: "numeric",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
    timeZone,
    timeZoneName: "short",
  }).format(new Date(iso));
}

/** Round tick positions covering [min, max], about `target` of them. */
export function niceTicks(min: number, max: number, target = 4): { ticks: number[]; digits: number } {
  if (max <= min) return { ticks: [min], digits: scoreDigits(min) };
  const raw = (max - min) / target;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * power).find((s) => s >= raw * 0.999) ?? 10 * power;
  const digits = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  const ticks: number[] = [];
  for (let i = Math.ceil(min / step - 1e-9); i * step <= max + step * 1e-9; i++) ticks.push(Number((i * step).toFixed(digits)));
  return { ticks, digits };
}

import type { Competition, Experiment, RunningJob, Snapshot } from "./snapshot";

export const OFFLINE_AFTER_MS = 3 * 60 * 1000;

export type LiveState = "training" | "thinking" | "idle" | "offline";

/** A snapshot dated well into the future means a broken clock, so it counts as offline as well. */
export function isOffline(generatedAt: string, now: number): boolean {
  return Math.abs(now - Date.parse(generatedAt)) > OFFLINE_AFTER_MS;
}

export function liveState(snapshot: Snapshot, now: number): LiveState {
  return isOffline(snapshot.generated_at, now) ? "offline" : snapshot.agent.state;
}

export const stateLabel: Record<LiveState, string> = {
  training: "Live, training",
  thinking: "Live, choosing what to try next",
  idle: "Live, waiting for work",
  offline: "Offline",
};

/** Seconds left, counted down from when the estimate was made. Null when there is no estimate. */
export function secondsLeft(job: RunningJob, generatedAt: string, now: number): number | null {
  if (job.eta_seconds === null) return null;
  return Math.max(0, job.eta_seconds - (now - Date.parse(generatedAt)) / 1000);
}

/** How to draw a job's progress: one row per practice exam, a plain row of steps, or nothing to show. */
export function progressForm(job: RunningJob): "rounds" | "steps" | "unknown" {
  if (!job.folds_total) return "unknown";
  return job.kind === "train" && job.folds_total >= 2 && job.folds_total <= 8 ? "rounds" : "steps";
}

/** How an experiment's answer bubble is filled in. */
export function bubbleRole(e: Experiment): "best" | "done" | "now" | "todo" | "failed" {
  if (e.new_best) return "best";
  if (e.status === "succeeded") return "done";
  if (e.status === "running") return "now";
  return e.status === "queued" ? "todo" : "failed";
}

type Standing = Pick<Competition, "status" | "rank" | "teams">;

/** Most interesting race first: open ones before the rest, and in both groups the best standing first and those
    without a rank last. */
export function byStanding(a: Standing, b: Standing): number {
  const place = (c: Standing) => (c.rank && c.teams ? c.rank / c.teams : null);
  const open = Number(b.status === "live") - Number(a.status === "live");
  const [x, y] = [place(a), place(b)];
  if (open || x === null || y === null) return open || Number(x === null) - Number(y === null);
  return x - y;
}

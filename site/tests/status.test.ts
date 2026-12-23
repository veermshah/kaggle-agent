import { describe, expect, it } from "vitest";
import type { RunningJob } from "@/lib/snapshot";
import { isOffline, progressForm, secondsLeft } from "@/lib/status";

const at = "2026-12-23T19:00:00+00:00";
const now = (s: number) => Date.parse(at) + s * 1000;
const job = (changes: Partial<RunningJob>): RunningJob => ({
  id: 1, competition: "x", kind: "train", model: "xgb", model_label: "XGBoost", resource: "gpu",
  started_at: at, folds_done: 2, folds_total: 5, eta_seconds: 340, plain: null, ...changes,
});

describe("status", () => {
  it("is offline once a snapshot is more than 3 minutes old", () => {
    expect(isOffline(at, now(180))).toBe(false);
    expect(isOffline(at, now(181))).toBe(true);
    expect(isOffline(at, now(-600))).toBe(true);
  });

  it("counts an estimate down and stops at zero", () => {
    expect(secondsLeft(job({}), at, now(40))).toBe(300);
    expect(secondsLeft(job({}), at, now(900))).toBe(0);
    expect(secondsLeft(job({ eta_seconds: null }), at, now(0))).toBeNull();
  });

  it("draws rounds only for a normal cross-validation run", () => {
    expect(progressForm(job({}))).toBe("rounds");
    expect(progressForm(job({ kind: "tune", folds_total: 40 }))).toBe("steps");
    expect(progressForm(job({ folds_total: 25 }))).toBe("steps");
    expect(progressForm(job({ folds_total: null }))).toBe("unknown");
    expect(progressForm(job({ folds_total: 0 }))).toBe("unknown");
  });
});

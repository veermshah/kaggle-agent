import { describe, expect, it } from "vitest";
import {
  formatClock,
  formatDuration,
  formatScore,
  formatSpan,
  isBetter,
  niceTicks,
  ordinal,
  timeAgo,
  topPercent,
} from "@/lib/format";

describe("scores", () => {
  it("keeps the decimals that matter", () => {
    expect(formatScore(0.84012)).toBe("0.84012");
    expect(formatScore(0.84)).toBe("0.84000");
    expect(formatScore(12.3456)).toBe("12.346");
    expect(formatScore(28341.27)).toBe("28,341.3");
    expect(formatScore(null)).toBe("–");
    expect(formatScore(Number.NaN)).toBe("–");
  });

  it("knows which direction is better", () => {
    expect(isBetter(0.9, 0.8, "maximize")).toBe(true);
    expect(isBetter(0.9, 0.8, "minimize")).toBe(false);
    expect(isBetter(0.8, 0.8, "minimize")).toBe(false);
  });
});

describe("times", () => {
  it("formats durations", () => {
    expect(formatDuration(0.4)).toBe("under 1 s");
    expect(formatDuration(42)).toBe("42 s");
    expect(formatDuration(120)).toBe("2 min");
    expect(formatDuration(210.4)).toBe("3 min 30 s");
    expect(formatDuration(3600)).toBe("1 h");
    expect(formatDuration(3599.6)).toBe("1 h");
    expect(formatDuration(7500)).toBe("2 h 5 min");
    expect(formatDuration(null)).toBe("–");
  });

  it("formats a stopwatch", () => {
    expect(formatClock(5)).toBe("0:05");
    expect(formatClock(724.9)).toBe("12:04");
    expect(formatClock(3724)).toBe("1:02:04");
    expect(formatClock(-3)).toBe("0:00");
  });

  it("formats how long ago something happened", () => {
    const at = "2026-12-23T19:00:00+00:00";
    const now = (s: number) => Date.parse(at) + s * 1000;
    expect(timeAgo(at, now(2))).toBe("just now");
    expect(timeAgo(at, now(-10))).toBe("just now");
    expect(timeAgo(at, now(59))).toBe("59 s ago");
    expect(timeAgo(at, now(185))).toBe("3 min ago");
    expect(timeAgo(at, now(3600))).toBe("1 hour ago");
    expect(formatSpan(2 * 86_400_000)).toBe("2 days");
  });
});

describe("rank", () => {
  it("rounds the percentile up, so it never flatters", () => {
    expect(topPercent(210, 2671)).toBe(8);
    expect(topPercent(1, 2671)).toBe(1);
    expect(topPercent(2671, 2671)).toBe(100);
    expect(topPercent(null, 2671)).toBeNull();
    expect(topPercent(3, null)).toBeNull();
    expect(topPercent(5, 4)).toBeNull();
  });

  it("writes ordinals", () => {
    expect([1, 2, 3, 4, 11, 12, 13, 21, 112, 2671].map(ordinal)).toEqual([
      "1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "112th", "2,671st",
    ]);
  });
});

describe("niceTicks", () => {
  it("gives round ticks inside a very narrow range", () => {
    const { ticks, digits } = niceTicks(0.83601, 0.84052);
    expect(ticks).toEqual([0.838, 0.84]);
    expect(digits).toBe(3);
  });

  it("copes with a flat range", () => {
    expect(niceTicks(5, 5).ticks).toContain(5);
  });
});

import { describe, expect, it } from "vitest";
import { makeTrack, nearest, pointOn, positionOf, rankAt } from "@/lib/track";

describe.each([
  ["desktop", 1500, 700],
  ["phone", 375, 900],
  ["wide and low", 2400, 420],
])("track on a %s screen", (_, width, height) => {
  const track = makeTrack(width, height, 6);

  it("starts bottom left and finishes top left", () => {
    expect(pointOn(track, 0, 0)).toEqual({ x: track.start, y: height - track.margin });
    const end = pointOn(track, 0, 1);
    expect(end.x).toBeCloseTo(track.finish);
    expect(end.y).toBeCloseTo(track.margin);
  });

  it("is one unbroken line inside the canvas, for every lane", () => {
    for (const offset of [0, track.band / 2, track.band]) {
      let last = pointOn(track, offset, 0);
      for (let i = 1; i <= 1000; i++) {
        const p = pointOn(track, offset, i / 1000);
        expect(Math.hypot(p.x - last.x, p.y - last.y)).toBeLessThan((2 * width + height) / 900);
        expect(p.x).toBeLessThanOrEqual(width);
        expect(p.y).toBeGreaterThanOrEqual(0);
        expect(p.y).toBeLessThanOrEqual(height);
        last = p;
      }
    }
  });

  it("finds the position under the pointer, and nothing off the track", () => {
    for (const position of [0.05, 0.4, 0.5, 0.9]) {
      const p = pointOn(track, track.band / 2, position);
      expect(nearest(track, p.x, p.y)).toBeCloseTo(position, 1);
    }
    expect(nearest(track, width * 0.3, height / 2)).toBeNull();
  });
});

describe("rank to position", () => {
  it("puts first place on the line and last place at the start", () => {
    expect(positionOf(1, 4319)).toBe(1);
    expect(positionOf(4319, 4319)).toBe(0);
    expect(positionOf(1, 1)).toBe(1);
  });

  it("goes back to the same rank", () => {
    for (const rank of [1, 2, 438, 4318, 4319]) expect(rankAt(positionOf(rank, 4319), 4319)).toBe(rank);
  });
});

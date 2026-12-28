import { ImageResponse } from "next/og";

export const size = { width: 180, height: 180 };
export const contentType = "image/png";

/** The same picture as icon.svg: two lanes of the track, with the agent out in front. */
export default function AppleIcon() {
  const lane = (inset: number, color: string) => ({
    position: "absolute" as const,
    left: 11 + inset,
    top: 28 + inset,
    width: 158 - 2 * inset,
    height: 124 - 2 * inset,
    borderRadius: 62 - inset,
    border: `18px solid ${color}`,
  });
  return new ImageResponse(
    (
      <div style={{ width: "100%", height: "100%", display: "flex", background: "#8fd0f3" }}>
        <div style={lane(0, "#ee6a2c")} />
        <div style={lane(18, "#1c4e9e")} />
        <div style={{ position: "absolute", left: 90, top: 15, width: 62, height: 62, borderRadius: 31, border: "10px solid #0e2a47", background: "#ffd21f" }} />
      </div>
    ),
    size,
  );
}

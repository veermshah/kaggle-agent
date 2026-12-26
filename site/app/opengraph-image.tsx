import { readFile } from "node:fs/promises";
import path from "node:path";
import { ImageResponse } from "next/og";

export const alt = "An AI agent is racing thousands of teams on Kaggle. Watch it live.";
export const size = { width: 1200, height: 630 };
export const contentType = "image/png";

const font = (name: string) => readFile(path.join(process.cwd(), `assets/fonts/archivo-latin-${name}.woff`));

const LANES = ["#ee6a2c", "#f5a11d", "#6db33f", "#1fa07a", "#2c8bd4", "#1c4e9e"];
const LANE = 19;

/** Says only what is always true: link previews are cached for days, so live numbers would go stale. */
export default async function OpenGraphImage() {
  const [heavy, medium] = await Promise.all([font("condensed-900"), font("normal-600")]);
  return new ImageResponse(
    (
      <div style={{ width: "100%", height: "100%", display: "flex", background: "#8fd0f3", color: "#0e2a47", fontFamily: "Archivo" }}>
        {LANES.map((color, i) => (
          // Each lane starts off the left edge, so only its right-hand bend shows.
          <div
            key={color}
            style={{
              position: "absolute",
              left: -400,
              top: 18 + i * LANE,
              width: 1582 - i * LANE,
              height: 594 - 2 * i * LANE,
              borderRadius: 297 - i * LANE,
              border: `${LANE - 2}px solid ${color}`,
            }}
          />
        ))}
        <div style={{ position: "absolute", left: 806, top: 43, width: 64, height: 64, borderRadius: 32, border: "9px solid #0e2a47", background: "#ffd21f" }} />
        <div style={{ position: "absolute", left: 64, top: 150, width: 790, display: "flex", fontFamily: "Archivo Condensed", fontSize: 92, lineHeight: 0.96 }}>
          An AI agent is racing thousands of teams on Kaggle
        </div>
        <div style={{ position: "absolute", left: 66, top: 438, display: "flex", fontSize: 30 }}>Watch it live at kaggle.veermshah.com</div>
      </div>
    ),
    {
      ...size,
      fonts: [
        { name: "Archivo Condensed", data: heavy, weight: 900 },
        { name: "Archivo", data: medium, weight: 600 },
      ],
    },
  );
}

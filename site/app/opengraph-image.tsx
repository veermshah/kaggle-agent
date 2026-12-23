import { readFile } from "node:fs/promises";
import path from "node:path";
import { ImageResponse } from "next/og";

export const alt = "An AI agent is entering Kaggle competitions on its own. Watch it work.";
export const size = { width: 1200, height: 630 };
export const contentType = "image/png";

const font = (weight: number) =>
  readFile(path.join(process.cwd(), `assets/fonts/atkinson-hyperlegible-next-latin-${weight}-normal.woff`));

/** Says only what is always true: link previews are cached for days, so live numbers would go stale. */
export default async function OpenGraphImage() {
  const [medium, heavy] = await Promise.all([font(500), font(800)]);
  const rows = [0, 1, 2, 3, 4];
  return new ImageResponse(
    (
      <div style={{ width: "100%", height: "100%", display: "flex", background: "#ffffff", color: "#1d2428", fontFamily: "Atkinson" }}>
        <div style={{ width: 650, display: "flex", flexDirection: "column", justifyContent: "space-between", padding: "64px 40px 60px 64px" }}>
          <div style={{ fontSize: 68, fontWeight: 800, lineHeight: 1.05, letterSpacing: "-0.02em" }}>
            An AI agent is entering Kaggle competitions on its own
          </div>
          <div style={{ display: "flex", flexDirection: "column", fontSize: 32 }}>
            <span>Watch it work</span>
            <span style={{ color: "#0b6b4a" }}>kaggle.veermshah.com</span>
          </div>
        </div>
        <div style={{ width: 550, display: "flex", flexDirection: "column", justifyContent: "center", background: "#f0f7f2", borderLeft: "4px solid #0b6b4a" }}>
          {rows.map((row) => (
            <div key={row} style={{ display: "flex", alignItems: "center", height: 100, background: row % 2 ? "#f0f7f2" : "#e0efe5" }}>
              <div style={{ width: 36, height: 18, background: "#2a3135", marginRight: 34 }} />
              {rows.map((part) => {
                const test = part === row;
                const background = !test ? "#ffffff" : row < 2 ? "#2a3135" : row === 2 ? "#ffdc52" : "#ffffff";
                return (
                  <div
                    key={part}
                    style={{
                      width: 74,
                      height: 50,
                      marginRight: 16,
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "center",
                      borderRadius: "50%",
                      border: test ? `4px solid ${row > 2 ? "#0b6b4a" : "#2a3135"}` : "3px solid #b9d4c4",
                      background,
                      color: test && row < 2 ? "#ffffff" : test && row === 2 ? "#1d2428" : "#0b6b4a",
                      fontSize: 26,
                    }}
                  >
                    {"ABCDE"[part]}
                  </div>
                );
              })}
            </div>
          ))}
        </div>
      </div>
    ),
    {
      ...size,
      fonts: [
        { name: "Atkinson", data: medium, weight: 500 },
        { name: "Atkinson", data: heavy, weight: 800 },
      ],
    },
  );
}

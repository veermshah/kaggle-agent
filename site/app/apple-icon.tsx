import { ImageResponse } from "next/og";

export const size = { width: 180, height: 180 };
export const contentType = "image/png";

export default function AppleIcon() {
  const oval = (background: string, border = "#ffffff") => ({
    width: 58,
    height: 42,
    borderRadius: "50%",
    border: `8px solid ${border}`,
    background,
  });
  return new ImageResponse(
    (
      <div style={{ width: "100%", height: "100%", display: "flex", flexWrap: "wrap", alignContent: "center", justifyContent: "center", gap: "34px 16px", background: "#0b6b4a" }}>
        <div style={oval("#ffffff")} />
        <div style={oval("#0b6b4a")} />
        <div style={oval("#0b6b4a")} />
        <div style={oval("#ffdc52", "#ffdc52")} />
      </div>
    ),
    size,
  );
}

import { readFileSync } from "node:fs";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { handleIngest, isAuthorized, MAX_BODY_BYTES } from "@/lib/ingest";
import type { Snapshot } from "@/lib/snapshot";

const TOKEN = "a-long-test-token";
const fixture = () => JSON.parse(readFileSync("fixtures/live.json", "utf8"));

const post = (body: BodyInit, authorization: string | null = `Bearer ${TOKEN}`) =>
  new Request("http://localhost/api/ingest", {
    method: "POST",
    headers: { "content-type": "application/json", ...(authorization && { authorization }) },
    body,
    // Node needs this to send a stream.
    ...(body instanceof ReadableStream && { duplex: "half" }),
  });

const save = vi.fn<(snapshot: Snapshot) => Promise<void>>();
const ingest = (request: Request, token: string | undefined = TOKEN) => handleIngest(request, { token, save });

beforeEach(() => {
  save.mockReset().mockResolvedValue();
});

describe("isAuthorized", () => {
  it("accepts only the exact bearer token", () => {
    expect(isAuthorized(`Bearer ${TOKEN}`, TOKEN)).toBe(true);
    expect(isAuthorized(`Bearer ${TOKEN}x`, TOKEN)).toBe(false);
    expect(isAuthorized(`Bearer ${TOKEN.slice(0, -1)}`, TOKEN)).toBe(false);
    expect(isAuthorized(TOKEN, TOKEN)).toBe(false);
    expect(isAuthorized(`Basic ${TOKEN}`, TOKEN)).toBe(false);
    expect(isAuthorized(null, TOKEN)).toBe(false);
  });

  it("fails closed when no token is configured", () => {
    expect(isAuthorized("Bearer ", undefined)).toBe(false);
    expect(isAuthorized("Bearer undefined", undefined)).toBe(false);
    expect(isAuthorized("Bearer ", "")).toBe(false);
  });
});

describe("handleIngest", () => {
  it("stores a valid snapshot unchanged", async () => {
    const response = await ingest(post(JSON.stringify(fixture())));
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({ ok: true });
    expect(save).toHaveBeenCalledExactlyOnceWith(fixture());
  });

  it("still accepts a publisher that knows nothing of other computers or judged competitions", async () => {
    const old = fixture();
    delete old.machine.others;
    for (const c of old.competitions) {
      delete c.format;
      delete c.about;
    }
    expect((await ingest(post(JSON.stringify(old)))).status).toBe(200);
    const saved = save.mock.calls[0][0];
    expect(saved.machine.others).toEqual([]);
    expect(saved.competitions[0]).toMatchObject({ format: "scored", about: null });
  });

  it("drops anything extra said about another computer", async () => {
    const doc = fixture();
    doc.machine.others[0].ssh = "someone@10.9.8.7";
    expect((await ingest(post(JSON.stringify(doc)))).status).toBe(200);
    expect(JSON.stringify(save.mock.calls[0][0])).not.toContain("10.9.8.7");
  });

  it("answers 401 to a bad, missing or unconfigured token, and stores nothing", async () => {
    const body = JSON.stringify(fixture());
    expect((await ingest(post(body, "Bearer nope"))).status).toBe(401);
    expect((await ingest(post(body, null))).status).toBe(401);
    expect((await handleIngest(post(body), { token: undefined, save })).status).toBe(401);
    expect(save).not.toHaveBeenCalled();
  });

  it("answers 413 when the body is too large, even without a Content-Length", async () => {
    expect((await ingest(post(" ".repeat(MAX_BODY_BYTES + 1)))).status).toBe(413);

    let sent = 0;
    const endless = new ReadableStream<Uint8Array>({
      pull(controller) {
        sent += 100_000;
        controller.enqueue(new Uint8Array(100_000).fill(32));
      },
    });
    expect((await ingest(post(endless))).status).toBe(413);
    expect(sent).toBeLessThan(MAX_BODY_BYTES * 2);
    expect(save).not.toHaveBeenCalled();
  });

  it("strips every key outside the contract, at every level", async () => {
    const body = fixture();
    body.hostname = "SECRET";
    body.agent.pid = "SECRET";
    body.machine.gpu.uuid = "SECRET";
    body.running[0].log_path = "SECRET";
    body.competitions[0].holdout = "SECRET";
    body.competitions[0].metric.source = "SECRET";
    body.competitions[0].progress[0].params = "SECRET";
    body.experiments[0].params = { depth: "SECRET" };
    body.submissions[0].file = "SECRET";
    body.activity[0].error = "SECRET";
    expect((await ingest(post(JSON.stringify(body)))).status).toBe(200);
    expect(JSON.stringify(save.mock.calls[0][0])).not.toContain("SECRET");
    expect(save).toHaveBeenCalledWith(fixture());
  });

  it("drops an experiment's idea until its competition has finished", async () => {
    const body = fixture();
    const open = body.experiments.find((e: { competition: string }) => e.competition === "playground-series-s6e12");
    const closed = body.experiments.find((e: { competition: string }) => e.competition === "playground-series-s5e5");
    open.note = "still secret";
    closed.note = "fine to share";
    await ingest(post(JSON.stringify(body)));
    const stored = save.mock.calls[0][0].experiments;
    expect(stored.find((e) => e.id === open.id)?.note).toBeNull();
    expect(stored.find((e) => e.id === closed.id)?.note).toBe("fine to share");
  });

  it("treats a missing optional field as null", async () => {
    const body = fixture();
    delete body.machine.gpu;
    delete body.competitions[0].rank;
    delete body.running[0].eta_seconds;
    expect((await ingest(post(JSON.stringify(body)))).status).toBe(200);
    const stored = save.mock.calls[0][0];
    expect(stored.machine.gpu).toBeNull();
    expect(stored.competitions[0].rank).toBeNull();
    expect(stored.running[0].eta_seconds).toBeNull();
  });

  it.each([
    ["not JSON", "{"],
    ["an empty body", ""],
    ["null", "null"],
    ["another contract version", JSON.stringify({ ...fixture(), v: 2 })],
    ["a missing section", JSON.stringify({ ...fixture(), competitions: undefined })],
    ["a time without a zone", JSON.stringify({ ...fixture(), generated_at: "2026-12-23T19:00:00" })],
    ["too many activity items", JSON.stringify({ ...fixture(), activity: Array(61).fill(fixture().activity[0]) })],
  ])("answers 422 to %s", async (_, body) => {
    expect((await ingest(post(body))).status).toBe(422);
    expect(save).not.toHaveBeenCalled();
  });

  it("refuses a competition link that does not go to Kaggle", async () => {
    for (const url of ["javascript:alert(1)", "https://www.kaggle.com.evil.example/", "http://www.kaggle.com/"]) {
      const body = fixture();
      body.competitions[0].url = url;
      expect((await ingest(post(JSON.stringify(body)))).status).toBe(422);
    }
  });

  it("answers 503 when storage fails", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    save.mockRejectedValue(new Error("down"));
    expect((await ingest(post(JSON.stringify(fixture())))).status).toBe(503);
  });
});

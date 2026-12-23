/**
 * Development only. Writes fixtures/live.json to the local store (.data/live.json) with its times moved to now.
 *
 *   npm run seed                 a training agent
 *   npm run seed -- thinking     alive, but nothing is training
 *   npm run seed -- idle         alive, with no work queued
 *   npm run seed -- offline      last heard from two hours ago
 *   npm run seed -- sparse       a brand-new agent: no GPU, no scores, almost everything null
 *   npm run seed -- empty        no snapshot at all
 *
 * Nothing in the app imports the fixture, so it cannot reach production.
 */
import { mkdir, readFile, rm, writeFile } from "node:fs/promises";

const scenarios = ["training", "thinking", "idle", "offline", "sparse", "empty"];
const scenario = process.argv[2] ?? "training";
if (!scenarios.includes(scenario)) {
  console.error(`Unknown scenario "${scenario}". Use one of: ${scenarios.join(", ")}.`);
  process.exit(1);
}

const store = new URL("../.data/live.json", import.meta.url);

if (scenario === "empty") {
  await rm(store, { force: true });
  console.log("Removed the local snapshot.");
  process.exit(0);
}

const snapshot = JSON.parse(await readFile(new URL("../fixtures/live.json", import.meta.url), "utf8"));
const age = scenario === "offline" ? 2 * 3600_000 : 0;
const shift = Date.now() - age - Date.parse(snapshot.generated_at);
const isTime = /^\d{4}-\d{2}-\d{2}T[\d:.]+(Z|[+-]\d{2}:\d{2})$/;

const move = (value) => {
  if (Array.isArray(value)) return value.map(move);
  if (value && typeof value === "object") return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, move(v)]));
  return typeof value === "string" && isTime.test(value) ? new Date(Date.parse(value) + shift).toISOString() : value;
};
const moved = move(snapshot);

if (scenario === "thinking" || scenario === "idle") {
  moved.agent.state = scenario;
  moved.agent.headline =
    scenario === "thinking" ? "Choosing the next experiment for Predicting Employee Attrition" : "Waiting for new work";
  moved.running = [];
}
if (scenario === "sparse") {
  const [first] = moved.competitions;
  moved.agent = {
    state: "training",
    headline: "Training a LightGBM model on Predicting Employee Attrition",
    since: null,
    totals: { experiments: 1, succeeded: 0, compute_hours: 0, submissions: 0, competitions: 1 },
  };
  moved.machine = { gpu: null, cpu_pct: 71, ram_pct: null, history: [] };
  moved.running = [
    { ...moved.running[1], started_at: null, folds_done: null, folds_total: null, eta_seconds: null },
  ];
  moved.competitions = [
    {
      ...first,
      deadline: null,
      task: null,
      best_cv: null,
      best_public: null,
      rank: null,
      teams: null,
      leader_score: null,
      experiments: 1,
      submissions: 0,
      progress: [],
      models: [],
    },
  ];
  moved.experiments = moved.experiments.slice(0, 1);
  moved.submissions = [];
  moved.activity = [];
}

await mkdir(new URL(".", store), { recursive: true });
await writeFile(store, JSON.stringify(moved));
console.log(`Wrote the "${scenario}" snapshot to ${store.pathname}`);

import { z } from "zod";

/**
 * The live snapshot contract (v1), mirrored from docs/live-snapshot.md.
 *
 * z.object() drops keys it does not know, so anything outside the contract is removed at the door and can
 * never be stored or served. Fields that may be unknown accept null or a missing key; both become null.
 */

const time = z.iso.datetime({ offset: true });
const text = (max: number) => z.string().max(max);
const count = z.number().int().nonnegative();
const orNull = <T extends z.ZodType>(schema: T) => schema.nullish().transform((v) => v ?? null);

const gpu = z.object({
  name: text(120),
  util_pct: orNull(z.number()),
  mem_used_mb: orNull(z.number()),
  mem_total_mb: orNull(z.number()),
  temp_c: orNull(z.number()),
  power_w: orNull(z.number()),
});

const history = z.array(z.object({ t: time, gpu: orNull(z.number()), cpu: orNull(z.number()) })).max(90);

/** Another computer the agent uses. The publisher reads it from afar, so it can be out of reach. */
const otherMachine = z.object({
  name: text(60),
  online: z.boolean(),
  read_at: orNull(time),
  agent_busy: z.boolean(),
  gpu: orNull(gpu),
  cpu_pct: orNull(z.number()),
  ram_pct: orNull(z.number()),
  history,
});

const running = z.object({
  id: count,
  competition: text(200),
  kind: z.enum(["train", "tune", "ensemble"]),
  model: orNull(text(80)),
  model_label: orNull(text(120)),
  resource: orNull(z.enum(["gpu", "cpu"])),
  started_at: orNull(time),
  folds_done: orNull(count),
  folds_total: orNull(count),
  eta_seconds: orNull(z.number()),
  plain: orNull(text(600)),
});

const competition = z.object({
  slug: text(200),
  title: text(300),
  // Rendered as a link, so only Kaggle itself is acceptable.
  url: text(500).regex(/^https:\/\/www\.kaggle\.com\//),
  status: z.enum(["live", "practice", "finished"]),
  deadline: orNull(time),
  format: z.enum(["scored", "judged"]).nullish().transform((v) => v ?? "scored"),
  about: orNull(text(600)),
  task: orNull(z.enum(["binary", "multiclass", "regression"])),
  metric: z.object({
    name: text(80),
    label: text(120),
    direction: z.enum(["maximize", "minimize"]),
    explain: orNull(text(600)),
  }),
  best_cv: orNull(z.number()),
  best_public: orNull(z.number()),
  best_private: orNull(z.number()),
  rank: orNull(count),
  teams: orNull(count),
  leader_score: orNull(z.number()),
  experiments: count,
  submissions: count,
  progress: z
    .array(z.object({ t: time, score: z.number(), id: orNull(count), model_label: orNull(text(120)) }))
    .max(1000),
  models: z
    .array(z.object({ model: text(80), label: text(120), best_cv: orNull(z.number()), runs: count }))
    .max(100),
});

const experiment = z.object({
  id: count,
  competition: text(200),
  kind: z.enum(["train", "tune", "ensemble"]),
  model: orNull(text(80)),
  model_label: orNull(text(120)),
  status: z.enum(["queued", "running", "succeeded", "failed", "timeout"]),
  cv: orNull(z.number()),
  new_best: z.boolean().nullish().transform((v) => v ?? false),
  seconds: orNull(z.number()),
  resource: orNull(z.enum(["gpu", "cpu"])),
  created_at: orNull(time),
  finished_at: orNull(time),
  plain: orNull(text(600)),
  note: orNull(text(2000)),
});

const submission = z.object({
  id: count,
  competition: text(200),
  submitted_at: orNull(time),
  cv: orNull(z.number()),
  public: orNull(z.number()),
  private: orNull(z.number()),
  status: z.enum(["submitted", "scored", "error"]),
  model_label: orNull(text(120)),
  by: orNull(z.enum(["agent", "human"])),
});

const activity = z.object({
  t: time,
  type: z.enum(["started", "finished", "new_best", "submitted", "scored", "failed", "joined", "paused"]),
  competition: orNull(text(200)),
  text: text(600),
});

export const snapshotSchema = z
  .object({
    v: z.literal(1),
    generated_at: time,
    agent: z.object({
      state: z.enum(["training", "thinking", "idle"]),
      headline: text(400),
      since: orNull(time),
      totals: z.object({
        experiments: count,
        succeeded: count,
        compute_hours: z.number().nonnegative(),
        submissions: count,
        competitions: count,
      }),
    }),
    machine: z.object({
      gpu: orNull(gpu),
      cpu_pct: orNull(z.number()),
      ram_pct: orNull(z.number()),
      history,
      others: z.array(otherMachine).max(8).nullish().transform((v) => v ?? []),
    }),
    running: z.array(running).max(50),
    competitions: z.array(competition).max(100),
    experiments: z.array(experiment).max(200),
    submissions: z.array(submission).max(1000),
    activity: z.array(activity).max(60),
  })
  .transform((snapshot) => {
    // The contract allows an experiment's idea (`note`) only once its competition is over. Enforce that here
    // too, so a publisher bug cannot leak one.
    const finished = new Set(snapshot.competitions.filter((c) => c.status === "finished").map((c) => c.slug));
    return {
      ...snapshot,
      experiments: snapshot.experiments.map((e) => (finished.has(e.competition) ? e : { ...e, note: null })),
    };
  });

export type Snapshot = z.output<typeof snapshotSchema>;
export type RunningJob = Snapshot["running"][number];
export type Competition = Snapshot["competitions"][number];
export type Experiment = Snapshot["experiments"][number];
export type Submission = Snapshot["submissions"][number];
export type Activity = Snapshot["activity"][number];
export type Machine = Snapshot["machine"];
export type OtherMachine = Machine["others"][number];
export type Direction = Competition["metric"]["direction"];

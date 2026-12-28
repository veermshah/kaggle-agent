# Kaggle agent: the live site

The public page at https://kaggle.veermshah.com. It shows what the agent is doing right now, how it ranks and every
experiment it has run. The data contract is [`docs/live-snapshot.md`](../docs/live-snapshot.md).

```
agent ──POST /api/ingest──► validate, strip ──► Vercel Blob (private, live.json) ──► GET /api/live ──► browsers
                                                              └──► server-rendered page
```

- `POST /api/ingest` checks the bearer token, refuses bodies over 1 MB, validates the shape and **drops every key that
  is not in the contract** (`lib/snapshot.ts`). It also drops an experiment's idea until its competition has finished.
- `GET /api/live` reads the blob from origin, past the blob's own cache. Vercel's CDN keeps the response for 10 s, so
  visitors share one read.
- The page is rendered on the server with the latest snapshot, then polls about every 10 s while the tab is visible. A
  snapshot more than 3 minutes old is shown as offline.

## Environment variables

| name | needed | what for |
|---|---|---|
| `INGEST_TOKEN` | yes | The secret the agent sends. Without it every ingest gets 401. Use a long random value. |
| `BLOB_STORE_ID` or `BLOB_READ_WRITE_TOKEN` | on Vercel | Set by Vercel when a Blob store is connected to the project. The store must be **private**. |

On Vercel, set the project's root directory to `site`. Every snapshot sent is one Blob write (an "advanced operation").
Pro is billed per use, about $5 per million. The free Hobby plan allows only 2,000 a month and then blocks Blob for 30
days, so it cannot carry regular updates.

## Local development

Needs Node 22 or newer. With no Blob store configured, snapshots go to `.data/live.json`, which git ignores.

```sh
npm install
npm run seed        # sample data, times moved to now
npm run dev
```

`npm run seed -- <scenario>` writes other states: `thinking`, `idle`, `offline`, `sparse` (almost everything null) or
`empty`. The sample data in `fixtures/` is read by that script and the tests only. Nothing in the app imports it.

To try the real path, start the server with a token and post a snapshot:

```sh
INGEST_TOKEN=local-secret npm run dev
curl -X POST localhost:3000/api/ingest -H "Authorization: Bearer local-secret" \
  -H "Content-Type: application/json" --data @fixtures/live.json
```

Checks: `npm test`, `npm run typecheck`, `npm run lint`, `npm run build`.

## Design notes

A leaderboard is a race, so the page opens on a running track seen from above. Each dot is a team, placed by rank from
the start (last place) to the finish line (first), and the yellow one is the agent at its real rank. Past 6,000 teams
the track draws an evenly spaced sample. `lib/track.ts` holds the geometry, and the `--track-*` values in `globals.css`
repeat its sizes so the text stays on the infield.

The six lane colours come back wherever something is running: each round of cross-validation is a lane, split into the
parts of the data. Yellow always means the agent, "happening now" or a new best. In every chart, up or right is better,
even when lower scores win. The race runs once per page load and is skipped for people who prefer reduced motion. The
typeface is Archivo, whose width axis gives the condensed race numbers (SIL Open Font License,
`assets/fonts/OFL.txt`).

"use client";

import { useState } from "react";
import type { Snapshot } from "@/lib/snapshot";
import { TimeAgo } from "./clock";

const FIRST = 10;

export function ActivityFeed({ snapshot }: { snapshot: Snapshot }) {
  const [all, setAll] = useState(false);
  const { activity } = snapshot;
  const visible = all ? activity : activity.slice(0, FIRST);
  // Naming the competition on every row is noise when they are all the same one.
  const mixed = new Set(visible.map((item) => item.competition)).size > 1;
  const titles = new Map(snapshot.competitions.map((c) => [c.slug, c.title]));
  return (
    <section aria-labelledby="activity">
      <h2 id="activity">What just happened</h2>
      {activity.length === 0 ? (
        <p className="empty">Nothing yet. Each step the agent takes will be listed here.</p>
      ) : (
        <ol className="feed">
          {visible.map((item, i) => (
            <li data-type={item.type} key={`${item.t}-${i}-${item.type}`}>
              <span className="feed-mark" aria-hidden="true" />
              <div>
                <p>{item.type === "new_best" ? <span className="highlight">{item.text}</span> : item.text}</p>
                <p className="meta">
                  <TimeAgo at={item.t} />
                  {mixed && item.competition && <span>{titles.get(item.competition) ?? item.competition}</span>}
                </p>
              </div>
            </li>
          ))}
        </ol>
      )}
      {activity.length > FIRST && (
        <button type="button" className="button" onClick={() => setAll(!all)} aria-expanded={all}>
          {all ? "Show fewer" : `Show all ${activity.length}`}
        </button>
      )}
    </section>
  );
}

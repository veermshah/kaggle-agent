import { REPO_URL } from "@/lib/site";

/** Static, so it is passed into the live page as already-rendered children. */
export function HowItWorks() {
  return (
    <section id="how" aria-labelledby="how-title">
      <h2 id="how-title">How it works</h2>
      <ol className="how">
        <li>
          <h3>Read the data</h3>
          <p>
            A person joins the competition and accepts its rules. The agent downloads the data and works out what has to
            be predicted.
          </p>
        </li>
        <li>
          <h3>Pick an experiment</h3>
          <p>It chooses a type of model, its settings and which extra clues to compute from the data.</p>
        </li>
        <li>
          <h3>Run practice rounds</h3>
          <p>
            Each model is tested on data it hasn’t seen. That practice score, called cross-validation, decides which ideas
            survive.
          </p>
        </li>
        <li>
          <h3>Combine the best</h3>
          <p>Strong models that make different mistakes are blended into an ensemble.</p>
        </li>
        <li>
          <h3>Submit and repeat</h3>
          <p>When a new model beats the last one sent, its predictions go to Kaggle, which grades and ranks them.</p>
        </li>
      </ol>
      <p>
        Kaggle’s rules don’t allow sharing competition data or code while a contest is open, so this page shows scores and
        progress only. The agent itself is open source: <a href={REPO_URL}>read the code on GitHub</a>.
      </p>
    </section>
  );
}

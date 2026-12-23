import { HowItWorks } from "@/components/HowItWorks";
import { LiveSite } from "@/components/LiveSite";
import { PORTFOLIO_URL, REPO_URL } from "@/lib/site";
import { readSnapshot } from "@/lib/store";

export const dynamic = "force-dynamic";

async function load() {
  try {
    return { initial: await readSnapshot(), serverNow: Date.now() };
  } catch (error) {
    // Still render the page: the browser keeps retrying /api/live.
    console.error("page: could not read the snapshot", error);
    return { initial: null, serverNow: Date.now() };
  }
}

export default async function Page({ searchParams }: PageProps<"/">) {
  const [{ initial, serverNow }, { competition }] = await Promise.all([load(), searchParams]);

  return (
    <>
      <a className="skip" href="#main">
        Skip to content
      </a>
      <header className="masthead">
        <p>Kaggle agent</p>
        <nav aria-label="Main">
          <a href="#how">How it works</a>
          <a href={REPO_URL}>GitHub</a>
        </nav>
      </header>
      <main id="main">
        <LiveSite
          initial={initial}
          serverNow={serverNow}
          initialCompetition={typeof competition === "string" ? competition : null}
          intro={
            <>
              <h1>An AI agent is entering Kaggle competitions on its own</h1>
              <p className="lead">
                Kaggle hosts machine-learning contests: every team gets the same data and tries to make the best
                predictions. This agent picks an idea, trains a model, grades it and tries again, all on one graphics card
                in <a href={PORTFOLIO_URL}>Veer Shah</a>’s computer.
              </p>
            </>
          }
          explainer={<HowItWorks />}
        />
      </main>
      <footer className="footer">
        <p>
          Built by <a href={PORTFOLIO_URL}>Veer Shah</a>. The <a href={REPO_URL}>code is on GitHub</a>. Not affiliated
          with Kaggle.
        </p>
      </footer>
    </>
  );
}

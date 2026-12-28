//! Command line. See README.md.

mod anneal;
mod construct;
mod line;
mod pairs;
mod puzzle;
mod rebuild;
mod rng;
mod schedule;
mod state;
mod store;
mod verify;
mod work;

use std::collections::BTreeMap;
use std::path::PathBuf;

const USAGE: &str = "usage:
  santa solve  --puzzles P.csv --state DIR --max-seconds N [--threads 4] [--kind fresh|reheat|cross|mix] [--others A.csv,DIR] [--base 60]
               [--longest 7200] [--rounds N] [--ids 0094,0235] [--sample 40] [--at-least LENGTH] [--trace]
               [--hot X] [--cold 0.01] [--rebuild 0.5] [--shrink 0.03] [--keep 200]
               [--grow 0] [--grow-spares 0.3] [--choosy 0.5]
  santa merge  --puzzles P.csv --state DIR --from DIR_OR_CSV
  santa export --puzzles P.csv --state DIR --out submission.csv
  santa stats  --puzzles P.csv --state DIR [--against DIR_OR_CSV]
  santa place  --puzzles P.csv --state DIR [--iters 3000]   how often the register allocation succeeds";

pub struct Args(BTreeMap<String, String>);

impl Args {
    fn get(&self, name: &str) -> Option<&str> {
        self.0.get(name).map(|s| s.as_str())
    }
    fn need(&self, name: &str) -> Result<&str, String> {
        self.get(name).ok_or(format!("--{name} is missing\n{USAGE}"))
    }
    fn num(&self, name: &str, default: f64) -> Result<f64, String> {
        self.get(name).map_or(Ok(default), |s| s.parse().map_err(|_| format!("--{name}: not a number: {s}")))
    }
}

fn run() -> Result<(), String> {
    let mut it = std::env::args().skip(1);
    let command = it.next().ok_or(USAGE)?;
    let mut args = Args(BTreeMap::new());
    while let Some(a) = it.next() {
        let name = a.strip_prefix("--").ok_or(format!("unexpected {a}\n{USAGE}"))?.to_string();
        let value = if name == "trace" { String::new() } else { it.next().ok_or(format!("--{name} needs a value"))? };
        args.0.insert(name, value);
    }
    let io = |e: std::io::Error| e.to_string();
    let mut puzzles = puzzle::load_puzzles(args.need("puzzles")?.as_ref()).map_err(io)?;
    let dir = PathBuf::from(args.need("state")?);
    let store = store::Store::open(&dir).map_err(io)?;
    match command.as_str() {
        "solve" => {
            if let Some(ids) = args.get("ids") {
                puzzles.retain(|p| ids.split(',').any(|i| p.id.ends_with(i)));
            }
            let shortest = args.num("at-least", 0.0)? as usize;
            puzzles.retain(|p| shortest == 0 || store.best(p).is_none_or(|b| b.len() >= shortest));
            let sample = args.num("sample", 0.0)? as usize;
            if sample > 0 {
                let step = puzzles.len() / sample;
                puzzles = puzzles.into_iter().skip(step / 2).step_by(step.max(1)).take(sample).collect();
            }
            work::solve(&puzzles, &store, &args)?;
        }
        "merge" => {
            let (n, saved) = store.merge(&puzzles, args.need("from")?.as_ref()).map_err(io)?;
            println!("{n} programs taken over, {saved} instructions saved");
        }
        "export" => println!("total {}", store.export(&puzzles, args.need("out")?.as_ref()).map_err(io)?),
        "stats" => {
            let other = args.get("against").map_or(Ok(Default::default()), |f| store::lengths(&puzzles, f.as_ref())).map_err(io)?;
            work::stats(&puzzles, &store, &other);
        }
        "place" => work::place(&puzzles, &store, args.num("iters", 3000.0)? as usize),
        _ => return Err(USAGE.into()),
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(2);
    }
}

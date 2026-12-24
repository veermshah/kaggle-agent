//! Spreads runs over the puzzles and threads until the time is up.

use crate::anneal::{Anneal, Params};
use crate::construct::{construct, plain};
use crate::puzzle::Puzzle;
use crate::rng::Rng;
use crate::schedule::schedule;
use crate::state::{State, SLOTS};
use crate::store::{programs, Running, Store};
use crate::verify::replay;
use crate::Args;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Leaves room for spares in a set's `SLOTS`.
const MOST_VALUES: usize = SLOTS - 60;

struct Queue {
    /// Finished runs per puzzle, and the puzzles being worked on.
    rounds: Vec<usize>,
    busy: Vec<bool>,
    broken_off: Vec<bool>,
    order: Vec<usize>,
}

struct Plan {
    deadline: f64,
    base: f64,
    longest: f64,
    /// Stop once every puzzle has this many finished runs.
    rounds: usize,
    kind: String,
    hot: Option<f64>,
    params: Params,
    /// Value sets of other programs, by puzzle, to cross the best one with.
    others: HashMap<String, Vec<Vec<u64>>>,
    /// Share of a fresh run spent on growing the set target by target, and the spares meanwhile.
    grow: f64,
    choosy: f64,
    grow_spares: f64,
}

pub fn solve(puzzles: &[Puzzle], store: &Store, args: &Args) -> Result<(), String> {
    let t0 = Instant::now();
    let plan = Plan {
        deadline: args.need("max-seconds")?.parse().map_err(|_| "--max-seconds: not a number")?,
        base: args.num("base", 60.0)?,
        longest: args.num("longest", 7200.0)?,
        rounds: args.num("rounds", 1e9)? as usize,
        kind: args.get("kind").unwrap_or("mix").into(),
        hot: args.get("hot").map(|_| args.num("hot", 1.0)).transpose()?,
        others: match args.get("others") {
            Some(list) => other_sets(puzzles, list)?,
            None => HashMap::new(),
        },
        grow: args.num("grow", 0.0)?,
        choosy: args.num("choosy", 0.5)?,
        grow_spares: args.num("grow-spares", 0.3)?,
        params: {
            let d = Params::default();
            Params {
                cold: args.num("cold", d.cold)?,
                rebuild: args.num("rebuild", d.rebuild)?,
                shrink: args.num("shrink", d.shrink)?,
                keep: args.num("keep", d.keep as f64)? as usize,
                trace: args.get("trace").is_some(),
                ..d
            }
        },
    };
    let done = store.rounds();
    let mut order: Vec<usize> = (0..puzzles.len()).collect();
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64;
    let mut rng = Rng::new(now);
    for i in (1..order.len()).rev() {
        order.swap(i, rng.below(i + 1));
    }
    // Puzzles without a proper program come first.
    let lacking: Vec<bool> = puzzles.iter().map(|p| store.best(p).is_none_or(|b| b.len() > MOST_VALUES)).collect();
    order.sort_by_key(|&i| !lacking[i]);
    let rounds = |(p, &lacks): (&Puzzle, &bool)| if lacks { 0 } else { done.get(&p.id).copied().unwrap_or(0) };
    let queue = Mutex::new(Queue {
        rounds: puzzles.iter().zip(&lacking).map(rounds).collect(),
        busy: vec![false; puzzles.len()],
        broken_off: puzzles.iter().map(|p| store.running(&p.id).is_some()).collect(),
        order,
    });
    let threads = args.num("threads", 4.0)? as usize;
    std::thread::scope(|scope| {
        for k in 0..threads {
            let (queue, plan) = (&queue, &plan);
            let mut rng = Rng::new(now ^ (k as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let work = move || {
                while t0.elapsed().as_secs_f64() < plan.deadline {
                    let Some((i, round)) = queue.lock().unwrap().take(plan.rounds) else { return };
                    let finished = one_run(&puzzles[i], round, store, plan, t0, &mut rng);
                    let mut q = queue.lock().unwrap();
                    q.busy[i] = false;
                    q.rounds[i] += finished as usize;
                }
            };
            std::thread::Builder::new().stack_size(16 << 20).spawn_scoped(scope, work).unwrap();
        }
    });
    stats(puzzles, store, &HashMap::new());
    Ok(())
}

impl Queue {
    /// The puzzle with the fewest finished runs that nobody works on; one that was broken off goes first.
    fn take(&mut self, rounds: usize) -> Option<(usize, usize)> {
        let waiting = self.order.iter().filter(|&&i| !self.busy[i] && self.rounds[i] < rounds);
        let i = *waiting.min_by_key(|&&i| if self.broken_off[i] { 0 } else { self.rounds[i] + 1 })?;
        self.broken_off[i] = false;
        self.busy[i] = true;
        Some((i, self.rounds[i]))
    }
}

fn one_run(p: &Puzzle, round: usize, store: &Store, plan: &Plan, t0: Instant, rng: &mut Rng) -> bool {
    let best = store.best(p);
    let before = best.as_ref().map(|b| b.len());
    let run = store.running(&p.id).unwrap_or_else(|| {
        let kind = match (plan.kind.as_str(), &best) {
            (_, None) => "fresh",
            (_, Some(b)) if b.len() > MOST_VALUES => "fresh", // only the plain program so far
            ("mix", _) if plan.others.is_empty() => ["fresh", "reheat"][round % 2],
            ("mix", _) => ["cross", "fresh", "cross", "reheat"][round % 4],
            (k, _) => k,
        };
        let mut values = match &best {
            Some(b) if kind == "cross" => crossed(replay(p, b).unwrap(), plan.others.get(&p.id), rng),
            Some(b) if kind == "reheat" => replay(p, b).unwrap(),
            _ => construct(p, 0.0, 0.0, rng),
        };
        let mut start = State::new(p, &values).cost();
        // Long programs need more time per run, tiny ones hardly any.
        let size = best.as_ref().map_or(start, |b| b.len().min(start)) as f64 / 120.0;
        let seconds = (plan.base * size.powf(1.5) * 2f64.powi(round as i32 / 2)).clamp(0.2, plan.longest);
        let mut done = 0.0;
        if kind == "fresh" && plan.grow > 0.0 {
            done = plan.grow * seconds;
            values = construct(p, done, plan.grow_spares, rng);
            start = State::new(p, &values).cost();
        }
        Running { kind: kind.into(), seed: rng.next() >> 16, start, seconds, done, values }
    });
    let mut a = Anneal::new(p, &run.values, run.seed ^ run.done.to_bits());
    a.choosy = plan.choosy;
    let hot = plan.hot.unwrap_or(match run.kind.as_str() {
        "fresh" => 3.0,
        "cross" => 1.0,
        _ => 0.3,
    });
    let q = Params { seconds: run.seconds, hot, ..plan.params.clone() };
    let mut offered = usize::MAX;
    let finished = a.cool(&q, run.done, &mut |a, done| {
        if a.best_len() < offered {
            offered = a.best_len();
            let _ = store.offer(p, &a.best.as_ref().unwrap().0);
        }
        if let Err(e) = store.save_running(&p.id, &Running { done, values: a.s.values(), ..run.clone() }) {
            eprintln!("{}: {e}", p.id);
        }
        t0.elapsed().as_secs_f64() < plan.deadline
    });
    let end = a.best_len();
    let mut gain = 0;
    if let Some((prog, _)) = &a.best {
        gain = store.offer(p, prog).unwrap_or(0).max(before.map_or(0, |b| b.saturating_sub(end)));
    }
    if !finished {
        return false;
    }
    if a.best.is_none() && best.is_none() {
        let _ = store.offer(p, &plain(p)); // did not fit the registers; something valid until a later run does
    }
    store.clear_running(&p.id);
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs();
    let len = |n: Option<usize>| n.map_or(String::new(), |n| n.to_string());
    let ended = len(Some(end).filter(|&e| e != usize::MAX));
    let line = format!("{now},{},{},{},{},{:.1},{},{ended},{},{gain}", p.id, p.family(), run.kind, run.seed, run.seconds, run.start, len(before));
    println!("{line}");
    if plan.params.trace {
        println!("   {:?}", a.stats);
    }
    if let Err(e) = store.log(&line) {
        eprintln!("{e}");
    }
    true
}

/// The union of the best set and another one. Cooling prunes it to a mixture of the two, and unlike an exact
/// crossover it can bridge what does not fit together.
fn crossed(mut best: Vec<u64>, others: Option<&Vec<Vec<u64>>>, rng: &mut Rng) -> Vec<u64> {
    let own: HashSet<u64> = best.iter().copied().collect();
    let new = |o: &Vec<u64>| o.iter().filter(|v| !own.contains(v)).copied().collect::<Vec<u64>>();
    // Sets that differ in less than a tenth lead back to the same place.
    let far: Vec<Vec<u64>> = others.into_iter().flatten().map(new).filter(|n| n.len() * 10 > own.len()).collect();
    if !far.is_empty() {
        best.extend(&far[rng.below(far.len())]);
        best.truncate(MOST_VALUES);
    }
    best
}

/// Valid programs from a comma-separated list of CSV files and state directories, as value sets.
fn other_sets(puzzles: &[Puzzle], list: &str) -> Result<HashMap<String, Vec<Vec<u64>>>, String> {
    let mut sets: HashMap<String, Vec<Vec<u64>>> = HashMap::new();
    for from in list.split(',') {
        for (p, prog) in programs(puzzles, from.as_ref()).map_err(|e| format!("{from}: {e}"))? {
            if let Ok(v) = replay(p, &prog) {
                sets.entry(p.id.clone()).or_default().push(v);
            }
        }
    }
    Ok(sets)
}

pub fn stats(puzzles: &[Puzzle], store: &Store, other: &HashMap<String, usize>) {
    let mut by: BTreeMap<String, [usize; 6]> = BTreeMap::new();
    let mut missing = 0;
    for p in puzzles {
        let Some(b) = store.best(p) else {
            missing += 1;
            continue;
        };
        for key in [p.family(), "total".into()] {
            let e = by.entry(key).or_default();
            e[0] += 1;
            e[1] += b.len();
            if let Some(&o) = other.get(&p.id) {
                e[2] += o;
                e[3] += (b.len() < o) as usize;
                e[4] += (b.len() == o) as usize;
                e[5] += (b.len() > o) as usize;
            }
        }
    }
    println!("{:16} {:>7} {:>12} {:>8}  shorter equal longer", "family", "puzzles", "instructions", "other");
    for (k, e) in by {
        let pct = if e[2] > 0 { format!("{:+.2}%", 100.0 * (e[1] as f64 / e[2] as f64 - 1.0)) } else { String::new() };
        println!("{k:16} {:>7} {:>12} {:>8}  {:>7} {:>5} {:>6} {pct}", e[0], e[1], e[2], e[3], e[4], e[5]);
    }
    if missing > 0 {
        println!("{missing} puzzles have no program yet");
    }
}

/// Orders the value sets of the best programs from scratch, as a check on the register allocation.
pub fn place(puzzles: &[Puzzle], store: &Store, iters: usize) {
    let mut by: BTreeMap<String, [f64; 3]> = BTreeMap::new();
    let mut rng = Rng::new(1);
    for p in puzzles {
        let Some(values) = store.best(p).and_then(|b| replay(p, &b).ok()) else { continue };
        let s = State::new(p, &values);
        let t = Instant::now();
        let ok = schedule(&s, 1, iters, &mut rng).is_some();
        let e = by.entry(p.family()).or_default();
        e[0] += 1.0;
        e[1] += ok as u8 as f64;
        e[2] += t.elapsed().as_secs_f64() * 1e3;
    }
    for (k, e) in by {
        println!("{k:16} {:4} sets, {:4} placed, {:.1} ms each", e[0], e[1], e[2] / e[0]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crossing_adds_only_distant_sets() {
        let mut rng = Rng::new(1);
        let best: Vec<u64> = (1..=100).collect();
        let near: Vec<u64> = (5..=104).collect();
        let far: Vec<u64> = (60..=160).collect();
        assert_eq!(crossed(best.clone(), Some(&vec![near.clone()]), &mut rng), best);
        assert_eq!(crossed(best.clone(), None, &mut rng), best);
        assert_eq!(crossed(best, Some(&vec![near, far]), &mut rng), (1..=160).collect::<Vec<u64>>());
    }
}

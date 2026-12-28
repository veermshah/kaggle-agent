//! Command line of the packer. Run without arguments for the list of commands.
mod bank;
mod compose;
mod force;
mod geom;
mod hop;
mod library;
mod pair;
mod scan;
mod slp;
mod strip;
mod verify;

use bank::{base, grid_side, Bank};
use compose::Plan;
use geom::{Pack, Rng};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const HELP: &str = "squares COMMAND --state DIR [--threads N] [--max-seconds S] [--seed S]
  score                      certified score of the state, by range of n
  import --csv FILE [--source TEXT]   keep every better packing of a submission file
  merge --from DIR           keep every better packing and gadget of another state
  scan [--wmax W] [--hmax H] [--per-dm N] [--resume 1]   strip constructor plus LP on every gadget shape
  compose [--donors DIR]     cut gadgets out of the packings, recombine them for every n, repeat
  force [--n A-B] [--list FILE] [--round S]   overlap-energy search just under the present side
  hop [--mode gadgets|puzzles] [--n A-B] [--donors DIR] [--round S]   basin hopping where it pays
  grow [--evals N]           library of ribbons: best angle and phase per shape and surplus
  gadgets [--target DIR] [--reach F]   LP on library ribbons that are close to being useful
  pair [--library DIR] [--n A-B] [--reach F]   two library ribbons coupled at a joint
  polish [--n A-B]           LP polish of whole packings
  needs --target DIR         how far each gadget is from improving that state
  critical                   smallest gadget holding back each puzzle
  close                      dominance: drop a square, add a border
  export --csv FILE          submission file
  verify --csv FILE          certify a submission file without any state";

pub struct Args(HashMap<String, String>);

impl Args {
    pub fn get<T: std::str::FromStr>(&self, k: &str, d: T) -> T {
        self.0.get(k).and_then(|v| v.parse().ok()).unwrap_or(d)
    }
    pub fn text(&self, k: &str) -> Option<&str> {
        self.0.get(k).map(|s| s.as_str())
    }
    pub fn range(&self) -> (usize, usize) {
        let t = self.text("n").unwrap_or("1-1000");
        let (a, b) = t.split_once('-').unwrap_or((t, t));
        (a.parse().unwrap_or(1).max(1), b.parse().unwrap_or(1000).min(1000))
    }
}

/// Shared by all long commands: a deadline, a thread count and a task counter.
pub struct Crew {
    pub threads: usize,
    pub end: Instant,
    pub seed: u64,
}

impl Crew {
    fn new(a: &Args) -> Crew {
        Crew { threads: a.get("threads", 3), end: Instant::now() + Duration::from_secs_f64(a.get("max-seconds", 600.0)), seed: a.get("seed", 1) }
    }
    pub fn over(&self) -> bool {
        Instant::now() >= self.end
    }
    /// Call `f(task, rng)` for 0..count, in order, until done or out of time.
    pub fn run(&self, count: usize, f: impl Fn(usize, &mut Rng) + Sync) {
        let next = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..self.threads.max(1) {
                s.spawn(|| loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= count || self.over() {
                        break;
                    }
                    f(i, &mut Rng(self.seed.wrapping_mul(0x5851_F42D_4C95_7F2D) ^ (i as u64) << 20));
                });
            }
        });
    }
}

/// Present fraction of n = k*k + d in a state (1 when the grid is best).
pub fn fractions(b: &Bank) -> Vec<f64> {
    (0..=1000).map(|n| if n == 0 { 1.0 } else { (b.side(n) - base(n) as f64).min(1.0) }).collect()
}

pub fn puzzle(b: &Bank, n: usize) -> Pack {
    let (_, _, sq) = b.load(n);
    let k = base(n) as f64;
    let mut p = Pack { w: k, h: k, f: 0.0, keep: (false, false), sq };
    p.fit();
    p
}

/// Gadgets of a state plus rectangles cut from its packings (and from `donors`).
pub fn donors(states: &[&Bank], crew: &Crew) -> Vec<(Pack, String)> {
    let best: Mutex<HashMap<(usize, usize, usize, bool, bool), (f64, Pack, String)>> = Default::default();
    let put = |g: Pack, src: &str| {
        let g = if g.w > g.h { g.transpose() } else { g };
        let dm = g.sq.len() - (g.w * g.h) as usize;
        let key = (g.w as usize, g.h as usize, dm, g.keep.0, g.keep.1);
        let mut m = best.lock().unwrap();
        if m.get(&key).map_or(true, |o| g.f < o.0) {
            m.insert(key, (g.f, g, src.to_string()));
        }
    };
    for b in states {
        for (g, src) in b.gadgets() {
            put(g, &src);
        }
        let f = fractions(b);
        let ns: Vec<usize> = (2..=1000).filter(|&n| f[n] < 0.99999 && n > base(n) * base(n)).collect();
        let all = Crew { threads: crew.threads, end: Instant::now() + Duration::from_secs(3600), seed: 1 };
        all.run(ns.len(), |i, _| {
            let n = ns[i];
            let p = puzzle(b, n);
            let w = p.w + p.f;
            let mirror = Pack { sq: p.sq.iter().map(|s| geom::Sq { x: w - s.x, y: s.y, a: -s.a }).collect(), ..p.clone() };
            for q in [&p, &mirror] {
                let mut seen: HashMap<(usize, usize, usize), u8> = HashMap::new();
                for (cw, ch, dm, x0, y0) in compose::crops(q) {
                    // A few copies per shape: they differ in which corner cells are empty.
                    let c = seen.entry((cw, ch, dm)).or_default();
                    if *c >= 6 {
                        continue;
                    }
                    let key = (cw.min(ch), cw.max(ch), dm);
                    let known = {
                        let m = best.lock().unwrap();
                        [(false, false), (true, false), (false, true), (true, true)]
                            .iter()
                            .all(|k| m.get(&(key.0, key.1, key.2, k.0, k.1)).is_some_and(|o| o.0 <= p.f + 1e-12))
                    };
                    if known {
                        continue;
                    }
                    *c += 1;
                    let g = compose::cut(q, cw, ch, x0, y0);
                    if g.sq.len() == cw * ch + dm {
                        put(g, &format!("crop of {n}"));
                    }
                }
            }
        });
    }
    let mut v: Vec<_> = best.into_inner().unwrap().into_values().map(|(_, g, s)| (g, s)).collect();
    v.sort_by(|a, b| (a.0.w, a.0.h, a.0.sq.len(), a.0.keep).partial_cmp(&(b.0.w, b.0.h, b.0.sq.len(), b.0.keep)).unwrap());
    v
}

fn compose_cmd(b: &Bank, a: &Args, crew: &Crew) {
    let extra = a.text("donors").map(Bank::open);
    for round in 1.. {
        let mut states = vec![b];
        states.extend(extra.iter());
        let gs: Vec<(Pack, String)> = donors(&states, crew);
        let packs: Vec<Pack> = gs.iter().map(|g| g.0.clone()).collect();
        let plan = Plan::new(&packs);
        let gain = Mutex::new((0usize, 0.0));
        let now = fractions(b);
        crew.run(1000, |i, _| {
            let n = i + 1;
            let k = base(n);
            let d = n - k * k;
            if d == 0 || plan.best(k, d) >= now[n] - 1e-9 {
                return;
            }
            if let Some(mut p) = plan.build(k, d, &packs) {
                if p.min_gap() < -1e-9 {
                    // A small gadget that keeps both corners clear cannot be pushed away from both cells
                    // when the box is larger than it needs; the slack is there, so let the LP find it.
                    p = slp::quench(&p, &slp::Opts { start: 0.05, stop: 1e-9, max_steps: 40, target: now[n] });
                }
                let dl = b.offer(n, &p, "composed");
                if dl > 0.0 {
                    let mut g = gain.lock().unwrap();
                    g.0 += 1;
                    g.1 += dl / (n as f64).sqrt();
                } else {
                    eprintln!("n {n}: composition at {:.6} did not certify (gap {:.1e})", p.f, p.min_gap());
                }
            }
        });
        let g = gain.into_inner().unwrap();
        println!("compose round {round}: {} gadgets, {} sizes better, score -{:.9}, now {:.9}", gs.len(), g.0, g.1, b.score());
        if g.0 == 0 || g.1 < 1e-9 || crew.over() {
            break;
        }
    }
}

/// n+1 minus a square, and a border of 2K+1 squares around n.
fn close(b: &Bank) -> usize {
    let mut won = 0;
    for n in (1..1000).rev() {
        if b.side(n + 1) < b.side(n) - 1e-12 {
            let mut p = puzzle(b, n + 1);
            // Prefer a square whose loss may free the box: a tilted one.
            let i = (0..=n).max_by(|&i, &j| p.sq[i].a.abs().total_cmp(&p.sq[j].a.abs())).unwrap();
            p.sq.remove(i);
            won += (b.offer(n, &p, &format!("{} minus one", n + 1)) > 0.0) as usize;
        }
    }
    for n in 1..1000 {
        let l = b.side(n);
        let m = n + 2 * (l + 1e-9).floor() as usize + 1;
        if m <= 1000 && l + 1.0 < b.side(m) - 1e-12 {
            let mut p = puzzle(b, n);
            let (l, k) = (p.w + p.f, (l + 1e-9).floor() as usize);
            for i in 0..k {
                p.sq.push(geom::Sq { x: l + 0.5, y: i as f64 + 0.5, a: 0.0 });
                p.sq.push(geom::Sq { x: i as f64 + 0.5, y: l + 0.5, a: 0.0 });
            }
            p.sq.push(geom::Sq { x: l + 0.5, y: l + 0.5, a: 0.0 });
            won += (b.offer(m, &p, &format!("{n} plus a border")) > 0.0) as usize;
        }
    }
    won
}

fn report(b: &Bank) {
    let mut tot = 0.0;
    for (lo, hi) in [(1, 100), (101, 324), (325, 500), (501, 750), (751, 1000)] {
        let s: f64 = (lo..=hi).map(|n| b.side(n) / (n as f64).sqrt() - 1.0).sum();
        tot += s;
        println!("n {lo:>4}-{hi:<4} {s:.9}");
    }
    println!("total {tot:.10}");
}

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = v.first() else {
        println!("{HELP}");
        return;
    };
    let a = Args(v[1..].chunks(2).filter(|c| c.len() == 2).map(|c| (c[0].trim_start_matches('-').to_string(), c[1].clone())).collect());
    if cmd == "verify" {
        let path = a.text("csv").expect("--csv");
        let got: HashMap<usize, Vec<geom::Sq>> = bank::read_csv(path).expect("read csv").into_iter().collect();
        let (mut tot, mut bad) = (0.0, 0);
        for n in 1..=1000 {
            let l = got.get(&n).and_then(|sq| bank::certify(sq)).unwrap_or_else(|| {
                bad += 1;
                println!("n {n}: missing or refused, charged the grid");
                grid_side(n) as f64
            });
            tot += l / (n as f64).sqrt() - 1.0;
        }
        println!("{bad} refused, score {tot:.10}");
        std::process::exit((bad > 0) as i32);
    }
    let b = Bank::open(a.text("state").expect("--state DIR"));
    let crew = Crew::new(&a);
    match cmd.as_str() {
        "score" => report(&b),
        "import" => {
            let src = a.text("source").unwrap_or("import").to_string();
            let (mut won, mut refused) = (0, 0);
            for (n, sq) in bank::read_csv(a.text("csv").expect("--csv")).expect("read csv") {
                if bank::certify(&sq).is_none() {
                    refused += 1;
                    continue;
                }
                won += (b.offer_exact(n, &sq, &src) > 0.0) as usize;
            }
            println!("{won} better, {refused} refused, score {:.10}", b.score());
        }
        "merge" => {
            let o = Bank::open(a.text("from").expect("--from DIR"));
            let mut won = 0;
            for n in 1..=1000 {
                if o.side(n) < b.side(n) - 1e-12 {
                    let (_, src, sq) = o.load(n);
                    won += (b.offer_exact(n, &sq, &src) > 0.0) as usize;
                }
            }
            let g = o.gadgets().iter().filter(|(g, s)| b.offer_gadget(g, s)).count();
            println!("{won} packings and {g} gadgets better, score {:.10}", b.score());
        }
        "scan" => scan::run(&b, &a, &crew),
        "compose" => {
            compose_cmd(&b, &a, &crew);
            println!("{} more by dominance", close(&b));
            report(&b);
        }
        "needs" => {
            // How far each gadget of this state is from improving the target state.
            let t = Bank::open(a.text("target").expect("--target DIR"));
            let all: Vec<Pack> = donors(&[&t, &b], &crew).into_iter().map(|g| g.0).collect();
            let (plan, now) = (Plan::new(&all), fractions(&t));
            for (g, src) in b.gadgets() {
                let (w, h) = (g.w as usize, g.h as usize);
                let dm = g.sq.len() - w * h;
                let (need, n) = plan.need(w, h, dm, g.keep, &|k, d| now.get(k * k + d).copied().unwrap_or(0.0));
                let had = all.iter().filter(|q| q.w <= g.w && q.h <= g.h && q.sq.len() as f64 - q.w * q.h >= dm as f64);
                let had = had.map(|q| q.f).fold(1.0, f64::min);
                println!("{w} {h} {dm} {}{} {:.6} need {need:.6} short {:.6} n {n} public {had:.6} {src}", g.keep.0 as u8, g.keep.1 as u8, g.f, g.f - need);
            }
        }
        "critical" => {
            // The smallest gadget that holds back each puzzle.
            let gs: Vec<Pack> = donors(&[&b], &crew).into_iter().map(|g| g.0).collect();
            let (plan, now) = (Plan::new(&gs), fractions(&b));
            let mut small: std::collections::BTreeMap<usize, &Pack> = Default::default();
            for g in &gs {
                let (w, h) = (g.w as usize, g.h as usize);
                let d0 = g.sq.len() - w * h;
                for n in 2..=1000 {
                    let (k, d) = (base(n), n - base(n) * base(n));
                    if d < d0 || w > k || h > k || (now[n] - g.f).abs() > 1e-9 {
                        continue;
                    }
                    let one = |a: usize, e: usize| if a == k && e == d { now[n] } else { 0.0 };
                    if plan.need(w, h, d0, g.keep, &one).1 == n && small.get(&n).map_or(true, |o| g.w * g.h < o.w * o.h) {
                        small.insert(n, g);
                    }
                }
            }
            for (n, g) in small {
                let k = base(n);
                println!("{n} {k} {} {:.6} {} {} {} {}{}", n - k * k, now[n], g.w, g.h, g.sq.len() - (g.w * g.h) as usize, g.keep.0 as u8, g.keep.1 as u8);
            }
        }
        "close" => {
            println!("{} better", close(&b));
            report(&b);
        }
        "force" => force::run(&b, &a, &crew),
        "hop" => hop::run(&b, &a, &crew),
        "grow" => library::grow(&b, &a, &crew),
        "gadgets" => library::gadgets(&b, &a, &crew),
        "pair" => pair::run(&b, &a, &crew),
        "polish" => hop::polish(&b, &a, &crew),
        "export" => {
            bank::write_csv(&b, a.text("csv").expect("--csv")).expect("write csv");
            report(&b);
        }
        _ => println!("{HELP}"),
    }
}

//! Basin hopping: disturb a cluster, repair it with everything else frozen, then re-optimise the whole.
use crate::bank::{base, Bank};
use crate::compose::Plan;
use crate::geom::{fold, Pack, Rng, Sq};
use crate::slp::{quench, repair, Opts};
use crate::{donors, fractions, puzzle, Args, Crew};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// One disturbed copy of `p`, or None if the cluster could not be repaired.
fn kick(p: &Pack, rng: &mut Rng) -> Option<Pack> {
    let tilted: Vec<usize> = (0..p.sq.len()).filter(|&i| p.sq[i].a.abs() > 1e-6).collect();
    if tilted.is_empty() {
        return None;
    }
    let c = p.sq[tilted[rng.below(tilted.len())]];
    let mut q = p.clone();
    let r = 1.0 + 1.6 * rng.f();
    let near = |s: &Sq, r: f64| (s.x - c.x).hypot(s.y - c.y) < r;
    let amp = 0.05 + 0.3 * rng.f();
    match rng.below(4) {
        0 => {
            // Turn a small cluster as a block.
            let t = 0.5 * rng.gauss() * amp / 0.2;
            let (n, co) = t.sin_cos();
            for s in q.sq.iter_mut().filter(|s| near(s, r)) {
                let (dx, dy) = (s.x - c.x, s.y - c.y);
                *s = Sq { x: c.x + dx * co - dy * n, y: c.y + dx * n + dy * co, a: fold(s.a + t) };
            }
        }
        1 => {
            // Give a cluster one common angle: upright, or that of another tilted square.
            let a = if rng.f() < 0.4 { 0.0 } else { p.sq[tilted[rng.below(tilted.len())]].a };
            for s in q.sq.iter_mut().filter(|s| near(s, r)) {
                s.a = a;
                s.x += 0.4 * amp * rng.gauss();
                s.y += 0.4 * amp * rng.gauss();
            }
        }
        2 => {
            // Slide a row of parallel squares along its own direction.
            let (n, co) = c.a.sin_cos();
            let (n, co) = if rng.f() < 0.5 { (n, co) } else { (co, -n) };
            let d = amp * if rng.f() < 0.5 { 2.0 } else { -2.0 };
            let len = 1.0 + 5.0 * rng.f();
            for s in q.sq.iter_mut() {
                let (dx, dy) = (s.x - c.x, s.y - c.y);
                if (dy * co - dx * n).abs() < 0.3 && (dx * co + dy * n).abs() < len && (s.a - c.a).abs() < 0.1 {
                    s.x += d * co;
                    s.y += d * n;
                }
            }
        }
        _ => {
            for s in q.sq.iter_mut().filter(|s| near(s, r)) {
                s.x += amp * rng.gauss();
                s.y += amp * rng.gauss();
                s.a = fold(s.a + amp * rng.gauss());
            }
        }
    }
    for s in &mut q.sq {
        let e = crate::geom::half(s.a);
        s.x = s.x.clamp(e, p.w + p.f - e);
        s.y = s.y.clamp(e, p.h + p.f - e);
    }
    let mob: Vec<bool> = q.sq.iter().map(|s| near(s, r + 1.3)).collect();
    repair(&q, &mob, 14)
}

/// Hop from `p` until the deadline; returns the best packing seen and the number of kicks and quenches.
pub fn climb(p: &Pack, rng: &mut Rng, end: Instant, temp: f64) -> (Pack, usize, usize) {
    let (mut best, mut cur) = (p.clone(), p.clone());
    let (mut kicks, mut quenches) = (0, 0);
    while Instant::now() < end {
        kicks += 1;
        let Some(q) = kick(&cur, rng) else { continue };
        quenches += 1;
        let mut q = quench(&q, &Opts { start: 0.03, stop: 1e-8, max_steps: 30, target: cur.f + temp });
        q.harden();
        if q.min_gap() < -1e-9 {
            continue;
        }
        if q.f < best.f - 1e-11 {
            best = q.clone();
        }
        if q.f < cur.f + temp * rng.f() {
            cur = q;
        } else if rng.f() < 0.02 {
            cur = best.clone();
        }
    }
    (best, kicks, quenches)
}

fn wanted(gs: &[Pack], plan: &Plan, now: &[f64]) -> Vec<(f64, usize, usize)> {
    let cur = |k: usize, d: usize| now.get(k * k + d).copied().unwrap_or(0.0);
    let mut v = vec![];
    for (i, g) in gs.iter().enumerate() {
        let (w, h) = (g.w as usize, g.h as usize);
        let (need, n) = plan.need(w, h, g.sq.len() - w * h, g.keep, &cur);
        // How far this gadget is from improving something; negative when it is already the bottleneck.
        if n > 0 {
            v.push((g.f - need, i, n));
        }
    }
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    v
}

pub fn run(b: &Bank, a: &Args, crew: &Crew) {
    let slice = Duration::from_secs_f64(a.get("round", 20.0));
    let temp = a.get("temp", 0.003);
    let (lo, hi) = a.range();
    let log = Mutex::new((0usize, 0.0, 0usize, 0usize));
    if a.text("mode") == Some("puzzles") {
        let now = fractions(b);
        let ns: Vec<usize> = (lo..=hi).filter(|&n| now[n] < 0.99999 && base(n) * base(n) != n).collect();
        let mut pass = 0;
        while !crew.over() && !ns.is_empty() {
            pass += 1;
            let c = Crew { seed: crew.seed + 1000 * pass, ..*crew };
            c.run(ns.len(), |i, rng| {
                let n = ns[i];
                let p = puzzle(b, n);
                let (q, k, z) = climb(&p, rng, (Instant::now() + slice).min(crew.end), temp);
                let dl = b.offer(n, &q, "hop");
                let mut l = log.lock().unwrap();
                *l = (l.0 + (dl > 0.0) as usize, l.1 + dl / (n as f64).sqrt(), l.2 + k, l.3 + z);
                if dl > 1e-9 {
                    println!("n {n}: {:.9} (-{dl:.2e})", b.side(n));
                }
            });
        }
    } else {
        let extra = a.text("donors").map(Bank::open);
        let mut states = vec![b];
        states.extend(extra.iter());
        let gs: Vec<Pack> = donors(&states, crew).into_iter().map(|g| g.0).collect();
        let plan = Plan::new(&gs);
        let now = fractions(b);
        let reach = a.get("reach", 0.02);
        let list: Vec<_> = wanted(&gs, &plan, &now).into_iter().filter(|x| x.0 < reach).collect();
        println!("{} gadgets within {reach} of improving a puzzle", list.len());
        crew.run(list.len(), |i, rng| {
            let (short, id, n) = list[i];
            let g = &gs[id];
            let (q, k, z) = climb(g, rng, (Instant::now() + slice).min(crew.end), temp);
            let better = q.f < g.f - 1e-9;
            if better {
                b.offer_gadget(&q, "hop");
            }
            let mut l = log.lock().unwrap();
            *l = (l.0 + better as usize, l.1 + (g.f - q.f), l.2 + k, l.3 + z);
            if better && q.f < g.f - short {
                println!("gadget {}x{}+{}: {:.6} -> {:.6}, helps n {n}", g.w, g.h, g.sq.len() - (g.w * g.h) as usize, g.f, q.f);
            }
        });
    }
    let l = log.into_inner().unwrap();
    println!("{} improved, total {:.3e}, {} kicks, {} quenches; score {:.10}", l.0, l.1, l.2, l.3, b.score());
}

pub fn polish(b: &Bank, a: &Args, crew: &Crew) {
    let (lo, hi) = a.range();
    let now = fractions(b);
    let ns: Vec<usize> = (lo..=hi).filter(|&n| now[n] < 0.99999 && base(n) * base(n) != n).collect();
    let gain = Mutex::new((0usize, 0.0));
    crew.run(ns.len(), |i, _| {
        let n = ns[i];
        let p = puzzle(b, n);
        let q = quench(&p, &Opts { start: a.get("start", 0.02), stop: 1e-10, max_steps: 40, target: f64::MAX });
        let dl = b.offer(n, &q, "polish");
        if dl > 0.0 {
            let mut g = gain.lock().unwrap();
            *g = (g.0 + 1, g.1 + dl / (n as f64).sqrt());
        }
    });
    let g = gain.into_inner().unwrap();
    println!("{} better, score -{:.9}, now {:.10}", g.0, g.1, b.score());
}

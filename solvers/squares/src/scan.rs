//! Sweep of the strip constructor over gadget shapes, with an LP quench of the most promising starts.
use crate::bank::Bank;
use crate::compose::{Plan, DM};
use crate::geom::{Pack, Rng};
use crate::slp::{quench, Opts};
use crate::library::tight;
use crate::strip::{build, phases, Shape};
use crate::{Args, Crew};
use std::f64::consts::FRAC_PI_4;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Copy)]
struct Start {
    f: f64,
    th: f64,
    ph: f64,
    tol: f64,
}

/// For each surplus dm, the starts with the smallest fraction, at most `per` and at different angles.
/// `need[dm]` is the fraction above which a gadget is of no use (0 when nobody wants it).
fn starts(w: usize, h: usize, keep: (bool, bool), per: usize, need: &[f64], step: f64, rng: &mut Rng) -> Vec<Vec<Start>> {
    let mut found: Vec<Vec<Start>> = vec![vec![]; DM + 1];
    let shift = rng.f();
    let wanted = || need.iter().copied().filter(|&f| f > 0.0);
    let low = wanted().fold(1.0, f64::min) - 0.07;
    let high = wanted().fold(0.0, f64::max) + 0.005;
    let mut f = low.max(0.45) + step * rng.f();
    while f < high.min(0.995) {
        let sh = Shape { w, h, f, keep };
        let mut angles: Vec<f64> = vec![];
        if step > 0.008 {
            angles.push(FRAC_PI_4);
            angles.extend((-66..=66).map(|i| FRAC_PI_4 + (i as f64 + 0.4 * (shift - 0.5)) * 0.01));
        }
        angles.extend(tight(w as f64 + f, w));
        angles.extend(tight(h as f64 + f, h).into_iter().map(|t| 2.0 * FRAC_PI_4 - t));
        for th in angles {
            let sec = 1.0 / th.cos();
            let more = [rng.f() * sec, rng.f() * sec];
            for ph in phases(&sh, th).into_iter().chain(more) {
                for tol in [0.0, 0.03 + 0.07 * rng.f()] {
                    let n = build(&sh, th, ph, tol, false).0;
                    let dm = (n - (w * h) as i32).min(DM as i32);
                    if dm <= 0 || f > need[dm as usize] + 0.005 || f < need[dm as usize] - 0.08 {
                        continue;
                    }
                    let list = &mut found[dm as usize];
                    let near = list.iter().filter(|s| (s.th - th).abs() < 0.025).count();
                    if list.len() < per && near < 2 {
                        list.push(Start { f, th, ph, tol });
                    }
                }
            }
        }
        f += step;
    }
    found
}

pub fn drop_extra(p: &mut Pack, n: usize, rng: &mut Rng) {
    while p.sq.len() > n {
        let tilted: Vec<usize> = (0..p.sq.len()).filter(|&i| p.sq[i].a.abs() > 1e-3).collect();
        let i = if tilted.is_empty() { p.sq.len() - 1 } else { tilted[rng.below(tilted.len())] };
        p.sq.swap_remove(i);
    }
}

pub fn run(b: &Bank, a: &Args, crew: &Crew) {
    let (wmax, hmax, per) = (a.get("wmax", 12), a.get("hmax", 31), a.get("per-dm", 4));
    let (wmin, hmin) = (a.get("wmin", 2), a.get("hmin", 2));
    // With a target state, only gadgets that would improve one of its puzzles are worth a quench.
    let target = a.text("target").map(Bank::open);
    let plan = target.as_ref().map(|t| {
        let gs: Vec<Pack> = crate::donors(&[t, b], crew).into_iter().map(|g| g.0).collect();
        (Plan::new(&gs), crate::fractions(t))
    });
    let step = a.get("step", 0.01);
    let margin = a.get("show", 0.0);
    let resume = a.get("resume", 0) == 1;
    let mut shapes = vec![];
    for w in wmin..=wmax {
        for h in w.max(hmin)..=hmax {
            for keep in [(false, false), (true, false), (true, true)] {
                shapes.push((w, h, keep));
            }
        }
    }
    // Small shapes first: they are cheap and enter most compositions.
    shapes.sort_by_key(|s| s.0 * s.1);
    if plan.is_some() {
        let mut rng = Rng(crew.seed);
        for i in (1..shapes.len()).rev() {
            shapes.swap(i, rng.below(i + 1));
        }
    }
    let marks = b.dir.join("scanned");
    std::fs::create_dir_all(&marks).expect("state dir");
    let (done, won) = (AtomicUsize::new(0), AtomicUsize::new(0));
    crew.run(shapes.len(), |i, rng| {
        let (w, h, keep) = shapes[i];
        let mark = marks.join(format!("{w}_{h}_{}{}", keep.0 as u8, keep.1 as u8));
        if resume && mark.exists() {
            return;
        }
        let need: Vec<f64> = (0..=DM)
            .map(|dm| match &plan {
                _ if dm == 0 => 0.0,
                Some((p, now)) => p.need(w, h, dm, keep, &|k, d| now.get(k * k + d).copied().unwrap_or(0.0)).0,
                None => 0.995,
            })
            .collect();
        if need.iter().all(|&f| f <= 0.0) {
            return;
        }
        let list = starts(w, h, keep, per, &need, step, rng);
        let mut better = f64::MAX;
        for dm in (1..list.len()).rev() {
            // A start with one square too many also serves the next smaller surplus.
            let mut own: Vec<Start> = list[dm].clone();
            if dm + 1 < list.len() {
                own.extend(list[dm + 1].iter().take(1));
            }
            let mut best = f64::MAX;
            for s in own {
                if crew.over() {
                    return;
                }
                let sh = Shape { w, h, f: s.f, keep };
                let mut p = build(&sh, s.th, s.ph, s.tol, true).1.unwrap();
                drop_extra(&mut p, w * h + dm, rng);
                if p.sq.len() != w * h + dm {
                    continue;
                }
                let goal = if plan.is_some() { need[dm] } else { best.min(better) };
                let mut q = quench(&p, &Opts { start: 0.04, stop: 1e-9, max_steps: 50, target: goal });
                q.harden();
                if q.f < best {
                    best = q.f;
                    if plan.is_some() && q.f < need[dm] - 1e-9 + margin && q.min_gap() > -1e-9 {
                        println!("{w}x{h}+{dm} {keep:?}: {:.6} against the needed {:.6} at {:.4} rad", q.f, need[dm], s.th);
                    }
                    if b.offer_gadget(&q, "strip") {
                        won.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            better = better.min(best);
        }
        std::fs::write(&mark, "").ok();
        let d = done.fetch_add(1, Ordering::Relaxed) + 1;
        if d % 50 == 0 {
            println!("{d} shapes, {} gadgets, last {w}x{h}", won.load(Ordering::Relaxed));
        }
    });
    println!("scan stopped after {} shapes of {}, {} gadget records", done.into_inner(), shapes.len(), won.into_inner());
}

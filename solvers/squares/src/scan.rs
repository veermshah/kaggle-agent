//! Sweep of the strip constructor over gadget shapes, with an LP quench of the most promising starts.
use crate::bank::Bank;
use crate::geom::{Pack, Rng};
use crate::slp::{quench, Opts};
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
fn starts(w: usize, h: usize, keep: (bool, bool), per: usize, rng: &mut Rng) -> Vec<Vec<Start>> {
    let mut found: Vec<Vec<Start>> = vec![vec![]; crate::compose::DM + 1];
    let shift = rng.f();
    let mut f = 0.47 + 0.01 * rng.f();
    while f < 0.995 {
        let sh = Shape { w, h, f, keep };
        for i in -66..=66 {
            let th = FRAC_PI_4 + if i == 0 { 0.0 } else { (i as f64 + 0.4 * (shift - 0.5)) * 0.01 };
            for ph in phases(&sh, th) {
                for tol in [0.0, 0.07] {
                    let n = build(&sh, th, ph, tol, false).0;
                    let dm = (n - (w * h) as i32).min(crate::compose::DM as i32);
                    if dm <= 0 {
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
        f += 0.01;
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
    let resume = a.get("resume", 0) == 1;
    let mut shapes = vec![];
    for w in 1..=wmax {
        for h in w..=hmax {
            for keep in [(false, false), (true, false), (true, true)] {
                shapes.push((w, h, keep));
            }
        }
    }
    // Small shapes first: they are cheap and enter most compositions.
    shapes.sort_by_key(|s| s.0 * s.1);
    let marks = b.dir.join("scanned");
    std::fs::create_dir_all(&marks).expect("state dir");
    let (done, won) = (AtomicUsize::new(0), AtomicUsize::new(0));
    crew.run(shapes.len(), |i, rng| {
        let (w, h, keep) = shapes[i];
        let mark = marks.join(format!("{w}_{h}_{}{}", keep.0 as u8, keep.1 as u8));
        if resume && mark.exists() {
            return;
        }
        let list = starts(w, h, keep, per, rng);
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
                let mut q = quench(&p, &Opts { start: 0.04, stop: 1e-9, max_steps: 50, target: best.min(better) });
                q.harden();
                if q.f < best {
                    best = q.f;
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

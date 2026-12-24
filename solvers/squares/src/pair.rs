//! Two ribbons coupled at a joint. Most of the best packings of large n are one tall and one wide ribbon of
//! opposite tilt that meet in the middle of the staircase and interlock there, so they cannot be cut into
//! gadgets with a clean seam. Here both ribbons are built separately for a side that is slightly too small,
//! put next to each other, and the LP is left to sort out the clash.
use crate::bank::{base, Bank};
use crate::compose::DM;
use crate::geom::{Pack, Rng, Sq};
use crate::library::{make, Library, Ribbon, WMIN};
use crate::slp::{quench, quench_roles, Opts, FIXED, FREE, RIDES};
use crate::{fractions, Args, Crew};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// Ribbon `a` in the upper left, `b` in the lower right, plain lattice in the other two corners.
fn join(a: &Pack, b: &Pack) -> (Pack, Vec<u8>) {
    let (w1, h2, f) = (a.w, b.h, a.f);
    let mut sq: Vec<Sq> = a.sq.iter().map(|s| Sq { y: s.y + h2, ..*s }).collect();
    sq.extend(b.sq.iter().map(|s| Sq { x: s.x + w1, ..*s }));
    let mut role = vec![FREE; sq.len()];
    for i in 0..w1 as usize {
        for j in 0..h2 as usize {
            sq.push(Sq { x: i as f64 + 0.5, y: j as f64 + 0.5, a: 0.0 });
            role.push(FIXED);
        }
    }
    for i in 0..b.w as usize {
        for j in 0..a.h as usize {
            sq.push(Sq { x: w1 + f + i as f64 + 0.5, y: h2 + f + j as f64 + 0.5, a: 0.0 });
            role.push(RIDES);
        }
    }
    (Pack { w: w1 + b.w, h: a.h + h2, f, keep: (false, false), sq }, role)
}

/// Total overlap depth, the cheap forecast of whether the LP will find room.
fn clash(p: &Pack) -> f64 {
    let pairs: f64 = crate::geom::near_pairs(&p.sq, 1.4143).into_iter().map(|(i, j)| -crate::geom::gap(&p.sq[i], &p.sq[j]).min(0.0)).sum();
    pairs
}

/// Take out squares until n are left, each time the one that overlaps its neighbours most.
pub fn thin(p: &mut Pack, role: &mut Vec<u8>, n: usize) {
    while p.sq.len() > n {
        let mut over = vec![0.0; p.sq.len()];
        for (i, j) in crate::geom::near_pairs(&p.sq, 1.4143) {
            let g = -crate::geom::gap(&p.sq[i], &p.sq[j]).min(0.0);
            over[i] += g;
            over[j] += g;
        }
        let i = (0..over.len()).max_by(|&i, &j| (role[i] == FREE, over[i]).partial_cmp(&(role[j] == FREE, over[j])).unwrap()).unwrap();
        p.sq.swap_remove(i);
        role.swap_remove(i);
    }
}

/// A joint worth trying: sizes of the first ribbon, both ribbons, and the squares to give up.
#[derive(Clone, Copy)]
pub struct Joint {
    w1: usize,
    h1: usize,
    a: (usize, Ribbon),
    b: (usize, Ribbon),
    spare: usize,
    f: f64,
}

impl std::fmt::Display for Joint {
    fn fmt(&self, o: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(o, "{}x{}+{}@{:.2} {}+{}@{:.2} spare {}", self.w1, self.h1, self.a.0, self.a.1.th, "", self.b.0, self.b.1.th, self.spare)
    }
}

/// All ways to cover n = k*k + d by two library ribbons whose own fractions are below `limit`.
pub fn joints(lib: &Library, k: usize, d: usize, limit: f64) -> Vec<Joint> {
    let mut v = vec![];
    let shelf = |w: usize, h: usize| -> Vec<Vec<Ribbon>> { (0..=DM).map(|dm| lib.get(w, h, 0, dm).into_iter().filter(|r| r.f < limit).collect()).collect() };
    for w1 in WMIN..=k - WMIN {
        for h1 in WMIN..=k - WMIN {
            let (s1, s2) = (shelf(w1, h1), shelf(k - w1, k - h1));
            for d1 in 1..=DM {
                for spare in 0..=3 {
                    if d + spare <= d1 || d + spare - d1 > DM {
                        continue;
                    }
                    let d2 = d + spare - d1;
                    for x in &s1[d1] {
                        for y in &s2[d2] {
                            v.push(Joint { w1, h1, a: (d1, *x), b: (d2, *y), spare, f: x.f.max(y.f) });
                        }
                    }
                }
            }
        }
    }
    v
}

pub fn run(b: &Bank, a: &Args, crew: &Crew) {
    let (lo, hi) = a.range();
    let lib = Library::load(&a.text("library").map_or_else(|| Bank { dir: b.dir.clone() }, Bank::open));
    let (reach, looks) = (a.get("reach", 0.006), a.get("looks", 60));
    let verbose = a.get("verbose", 0) == 1;
    let start = Instant::now();
    let now = Mutex::new(fractions(b));
    let ns: Vec<usize> = (lo..=hi).filter(|&n| base(n) >= 5 && n > base(n) * base(n) && now.lock().unwrap()[n] < 0.99999).collect();
    let (tries, wins) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let gain = Mutex::new(0.0);
    let each = a.get("each", 6);
    crew.run(usize::MAX, |_, rng| {
        let n = ns[rng.below(ns.len())];
        let (k, d) = (base(n), n - base(n) * base(n));
        let cur = now.lock().unwrap()[n];
        let all = joints(&lib, k, d, cur + reach);
        if all.is_empty() {
            return;
        }
        // Join many and optimise those that clash least.
        let mut seen: Vec<(f64, Joint, u64)> = vec![];
        for _ in 0..looks {
            let j = all[rng.below(all.len())];
            let seed = rng.next();
            if let Some((p, _)) = assemble(&j, k, n, cur, seed) {
                seen.push((clash(&p) + 20.0 * (j.f - cur).max(0.0), j, seed));
            }
        }
        seen.sort_by(|x, y| x.0.total_cmp(&y.0));
        for (c, j, seed) in seen.into_iter().take(each) {
            if crew.over() {
                return;
            }
            let cur = now.lock().unwrap()[n];
            let Some((p, role)) = assemble(&j, k, n, cur, seed) else { continue };
            tries.fetch_add(1, Ordering::Relaxed);
            let q = quench_roles(&p, Some(&role), &Opts { start: 0.04, stop: 1e-6, max_steps: 40, target: cur + 0.001 });
            let mut h = q.clone();
            h.harden();
            if verbose {
                println!("n {n} spare {} f {:.4} clash {c:.3} -> {:.5} short {:.5}", j.spare, j.f, h.f, h.f - cur);
            }
            if h.f > cur + 0.003 {
                continue;
            }
            let mut q = quench(&q, &Opts { start: 0.01, stop: 1e-9, max_steps: 40, target: cur });
            q.harden();
            if q.f > cur - 1e-9 {
                continue;
            }
            let dl = b.offer(n, &q, "pair");
            if dl > 0.0 {
                wins.fetch_add(1, Ordering::Relaxed);
                *gain.lock().unwrap() += dl / (n as f64).sqrt();
                now.lock().unwrap()[n] = b.side(n) - k as f64;
                println!(
                    "{:.0}s n {n} ({k}+{d}): {cur:.6} -> {:.6}  {}x{}+{} at {:.3}, {}x{}+{} at {:.3}, spare {}",
                    start.elapsed().as_secs_f64(), q.f, j.w1, j.h1, j.a.0, j.a.1.th, k - j.w1, k - j.h1, j.b.0, j.b.1.th, j.spare
                );
            }
        }
    });
    let g = gain.into_inner().unwrap();
    println!("{} tries, {} better, score -{g:.9}, now {:.10}", tries.into_inner(), wins.into_inner(), b.score());
}

/// The start for the LP; `seed` fixes how the ribbons are turned.
pub fn assemble(j: &Joint, k: usize, n: usize, cur: f64, seed: u64) -> Option<(Pack, Vec<u8>)> {
    let mut rng = Rng(seed);
    let f = j.f.max(cur - 0.004);
    let p1 = make(&j.a.1, j.w1, j.h1, 0, f, 0.0)?;
    let p2 = make(&j.b.1, k - j.w1, k - j.h1, 0, f, 0.0)?;
    let (p1, p2) = (if rng.f() < 0.5 { p1.rotate() } else { p1 }, if rng.f() < 0.5 { p2.rotate() } else { p2 });
    let (mut p, mut role) = join(&p1, &p2);
    thin(&mut p, &mut role, n);
    (p.sq.len() == n).then_some((p, role))
}

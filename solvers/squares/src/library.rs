//! The smallest fraction at which the strip constructor holds each surplus, for every ribbon shape: a search
//! over angle and phase that keeps a few different answers per case and can go on for as long as it is given.
//! These are true packings already; the LP then takes them further, alone (as gadgets) or in pairs.
use crate::bank::Bank;
use crate::compose::{Plan, DM, KM};
use crate::geom::{Pack, Rng};
use crate::slp::{quench, Opts};
use crate::strip::{build, phases, Shape};
use crate::{donors, fractions, Args, Crew};
use std::collections::HashMap;
use std::f64::consts::FRAC_PI_2;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Kept corners: none, one, both.
pub const KEEPS: [(bool, bool); 3] = [(false, false), (true, false), (true, true)];
const PER: usize = 6;
pub const WMIN: usize = 2;

#[derive(Clone, Copy, Debug)]
pub struct Ribbon {
    pub f: f64,
    pub th: f64,
    pub ph: f64,
}

/// Answers for one shape and keep class, by surplus, best first.
pub type Shelf = Vec<Vec<Ribbon>>;

pub struct Library {
    shelves: Vec<Mutex<Shelf>>,
}

pub fn shapes() -> Vec<(usize, usize, usize)> {
    let mut v = vec![];
    for w in WMIN..=KM {
        for h in w..=KM {
            for k in 0..3 {
                v.push((w, h, k));
            }
        }
    }
    v
}

/// Angles at which a row of b squares just fits a width: b cos(th) + sin(th) = wide.
pub fn tight(wide: f64, w: usize) -> Vec<f64> {
    let mut v = vec![];
    for b in w + 1..=w + 3 {
        let (r, phi) = ((b as f64).hypot(1.0), (1.0 / b as f64).atan());
        if wide < r {
            let d = (wide / r).acos();
            v.extend([phi + d, phi - d].into_iter().filter(|t| (0.05..1.5).contains(t)));
        }
    }
    v
}

fn insert(list: &mut Vec<Ribbon>, r: Ribbon) -> bool {
    let twin = |a: &Ribbon| (a.th - r.th).abs() < 0.012;
    if let Some(i) = list.iter().position(twin) {
        if list[i].f <= r.f + 1e-9 {
            return false;
        }
        list.remove(i);
    } else if list.len() >= PER && list.last().unwrap().f <= r.f {
        return false;
    }
    let i = list.partition_point(|a| a.f <= r.f);
    list.insert(i, r);
    // A better answer may now have twins behind it.
    let mut j = i + 1;
    while j < list.len() {
        if twin(&list[j]) { list.remove(j); } else { j += 1; }
    }
    list.truncate(PER);
    true
}

fn index(w: usize, h: usize, k: usize) -> usize {
    (w * (KM + 1) + h) * 3 + k
}

impl Library {
    fn path(b: &Bank) -> PathBuf {
        b.dir.join("library.txt")
    }

    pub fn load(b: &Bank) -> Library {
        let l = Library { shelves: (0..(KM + 1) * (KM + 1) * 3).map(|_| Mutex::new(vec![vec![]; DM + 1])).collect() };
        for line in std::fs::read_to_string(Self::path(b)).unwrap_or_default().lines() {
            let v: Vec<f64> = line.split(' ').filter_map(|t| t.parse().ok()).collect();
            if v.len() == 7 {
                let i = index(v[0] as usize, v[1] as usize, v[2] as usize);
                insert(&mut l.shelves[i].lock().unwrap()[v[3] as usize], Ribbon { f: v[4], th: v[5], ph: v[6] });
            }
        }
        l
    }

    pub fn save(&self, b: &Bank) {
        let mut out = String::new();
        for (w, h, k) in shapes() {
            for (dm, list) in self.shelves[index(w, h, k)].lock().unwrap().iter().enumerate() {
                for r in list {
                    out.push_str(&format!("{w} {h} {k} {dm} {:?} {:?} {:?}\n", r.f, r.th, r.ph));
                }
            }
        }
        let tmp = b.dir.join("library.tmp");
        std::fs::write(&tmp, out).and_then(|_| std::fs::rename(&tmp, Self::path(b))).expect("save library");
    }

    pub fn get(&self, w: usize, h: usize, k: usize, dm: usize) -> Vec<Ribbon> {
        if dm > DM || w.min(h) < WMIN {
            return vec![];
        }
        self.shelves[index(w.min(h), w.max(h), k)].lock().unwrap()[dm].clone()
    }

    /// Spend `evals` constructor calls on one shape.
    fn improve(&self, w: usize, h: usize, k: usize, evals: usize, rng: &mut Rng) -> usize {
        let mut shelf = self.shelves[index(w, h, k)].lock().unwrap().clone();
        let count = |f: f64, th: f64, ph: f64| (build(&Shape { w, h, f, keep: KEEPS[k] }, th, ph, 0.0, false).0 - (w * h) as i32).min(DM as i32);
        let near = |f: f64, th: f64| {
            let all = tight(w as f64 + f, w).into_iter().chain(tight(h as f64 + f, h).into_iter().map(|t| FRAC_PI_2 - t));
            all.min_by(|a, b| (a - th).abs().total_cmp(&(b - th).abs()))
        };
        let (mut used, mut won) = (0, 0);
        while used < evals {
            let full: Vec<usize> = (1..=DM).filter(|&d| !shelf[d].is_empty()).collect();
            let (f, th, ph, want);
            if full.is_empty() || rng.f() < 0.3 {
                f = 0.46 + 0.535 * rng.f();
                let mut t = 0.08 + (FRAC_PI_2 - 0.16) * rng.f();
                if rng.f() < 0.5 {
                    t = near(f, t).unwrap_or(t);
                }
                th = t;
                let ps = phases(&Shape { w, h, f, keep: KEEPS[k] }, th);
                ph = if rng.f() < 0.5 { ps[rng.below(ps.len())] } else { rng.f() / th.cos() };
                want = 1;
            } else {
                let d = full[rng.below(full.len())];
                let r = shelf[d][rng.below(shelf[d].len())];
                let scale = 10f64.powf(-3.0 * rng.f());
                f = r.f - 0.01 * scale * rng.f();
                let t = r.th + 0.03 * scale * rng.gauss();
                th = if rng.f() < 0.4 { near(f, r.th).unwrap_or(t) } else { t };
                ph = r.ph + if rng.f() < 0.3 { 0.0 } else { 0.3 * scale * rng.gauss() };
                want = d as i32;
            }
            if f < 0.45 || !(0.05..1.52).contains(&th) {
                used += 1;
                continue;
            }
            used += 1;
            let dm = count(f, th, ph);
            if dm < want {
                continue;
            }
            // Slide the side down as far as this angle and phase allow.
            let mut lo = f - 0.02;
            let mut hi = f;
            for _ in 0..12 {
                let m = 0.5 * (lo + hi);
                if count(m, th, ph) >= dm { hi = m } else { lo = m }
            }
            used += 12;
            won += insert(&mut shelf[dm as usize], Ribbon { f: hi, th, ph }) as usize;
        }
        *self.shelves[index(w, h, k)].lock().unwrap() = shelf;
        won
    }
}

pub fn make(r: &Ribbon, w: usize, h: usize, k: usize, f: f64, tol: f64) -> Option<Pack> {
    let p = build(&Shape { w: w.min(h), h: w.max(h), f, keep: KEEPS[k] }, r.th, r.ph, tol, true).1?;
    Some(if w > h { p.transpose() } else { p })
}

/// Search the library itself.
pub fn grow(b: &Bank, a: &Args, crew: &Crew) {
    let lib = Library::load(b);
    let all = shapes();
    let evals = a.get("evals", 3000);
    let mut round = 0;
    while !crew.over() {
        round += 1;
        let won = AtomicUsize::new(0);
        let c = Crew { seed: crew.seed.wrapping_add(round * 7919), ..*crew };
        c.run(all.len(), |i, rng| {
            let (w, h, k) = all[i];
            won.fetch_add(lib.improve(w, h, k, evals, rng), Ordering::Relaxed);
        });
        lib.save(b);
        let mut sum = 0.0;
        let mut cases = 0;
        for &(w, h, k) in &all {
            for list in lib.shelves[index(w, h, k)].lock().unwrap().iter().filter(|l| !l.is_empty()) {
                sum += 1.0 - list[0].f;
                cases += 1;
            }
        }
        println!("library round {round}: {} better answers, {cases} cases, total slack {sum:.4}", won.into_inner());
    }
}

/// LP on library ribbons that are close to improving the target state (or on all of them without one).
pub fn gadgets(b: &Bank, a: &Args, crew: &Crew) {
    let lib = Library::load(b);
    let target = a.text("target").map(Bank::open);
    let reach = a.get("reach", 0.02);
    let (mut list, now) = (vec![], target.as_ref().map(fractions));
    let gs: Vec<Pack> = match &target {
        Some(t) => donors(&[t, b], crew),
        None => donors(&[b], crew),
    }
    .into_iter()
    .map(|g| g.0)
    .collect();
    let mut have: HashMap<(usize, usize, usize, bool, bool), f64> = HashMap::new();
    for g in &gs {
        have.insert((g.w as usize, g.h as usize, g.sq.len() - (g.w * g.h) as usize, g.keep.0, g.keep.1), g.f);
    }
    let plan = Plan::new(&gs);
    for (w, h, k) in shapes() {
        for dm in 1..=DM {
            let rs = lib.get(w, h, k, dm);
            if rs.is_empty() {
                continue;
            }
            let need = match &now {
                Some(now) => plan.need(w, h, dm, KEEPS[k], &|k, d| now.get(k * k + d).copied().unwrap_or(0.0)).0,
                None => have.get(&(w, h, dm, KEEPS[k].0, KEEPS[k].1)).copied().unwrap_or(1.0),
            };
            list.extend(rs.into_iter().filter(|r| r.f < need + reach).map(|r| (r.f - need, w, h, k, dm, need, r)));
        }
    }
    list.sort_by(|x, y| x.0.total_cmp(&y.0));
    println!("{} ribbons to optimise", list.len());
    let (done, won, hit) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
    let drop = Mutex::new([0usize; 5]);
    crew.run(list.len(), |i, _| {
        let (_, w, h, k, dm, need, r) = list[i];
        let Some(mut p) = make(&r, w, h, k, r.f, 0.0) else { return };
        if p.sq.len() != w * h + dm {
            return;
        }
        p.keep = KEEPS[k];
        let mut q = quench(&p, &Opts { start: 0.03, stop: 1e-9, max_steps: 40, target: need });
        q.harden();
        done.fetch_add(1, Ordering::Relaxed);
        let cut = ((r.f - q.f) / 0.004).clamp(0.0, 4.0) as usize;
        drop.lock().unwrap()[cut] += 1;
        won.fetch_add(b.offer_gadget(&q, "ribbon") as usize, Ordering::Relaxed);
        if now.is_some() && q.f < need - 1e-9 && q.min_gap() > -1e-9 {
            hit.fetch_add(1, Ordering::Relaxed);
            println!("{w}x{h}+{dm} keep {k}: {:.6} beats the needed {need:.6} (ribbon {:.6} at {:.4})", q.f, r.f, r.th);
        }
    });
    println!("{} optimised, {} records, {} beat a need; side lost per ribbon in steps of 0.004: {:?}", done.into_inner(), won.into_inner(), hit.into_inner(), drop.into_inner().unwrap());
}

//! Search at a fixed side that is a little too small: squares may overlap, the overlap is an energy, and
//! L-BFGS plus local moves try to bring it to zero. A try costs milliseconds where the LP needs most of a
//! second, so the LP only sees layouts that already fit. (Ross Wade's public notes on a "force-guided hopper"
//! and on starting from the next larger puzzle with one square removed suggested both ingredients.)
use crate::bank::{base, Bank};
use crate::library::Library;
use crate::geom::{fold, half, near_pairs, Pack, Rng, Sq};
use crate::slp::{quench, quench_roles, Opts, FIXED, FREE, RIDES};
use crate::{fractions, puzzle, Args, Crew};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Depth and derivatives of one overlap: (depth, d/d(b.x), d/d(b.y), d/d(a.a), d/d(b.a)).
#[inline]
fn overlap(a: &Sq, ca: (f64, f64), b: &Sq, cb: (f64, f64)) -> Option<(f64, f64, f64, f64, f64)> {
    let (dx, dy) = (b.x - a.x, b.y - a.y);
    if dx * dx + dy * dy >= 2.0 {
        return None;
    }
    let ((s1, c1), (s2, c2)) = (ca, cb);
    let (dot, cross) = (c1 * c2 + s1 * s2, c1 * s2 - s1 * c2);
    let r = 0.5 + 0.5 * (dot.abs() + cross.abs());
    let (p1, p2, p3, p4) = (dx * c1 + dy * s1, dy * c1 - dx * s1, dx * c2 + dy * s2, dy * c2 - dx * s2);
    let m = p1.abs().max(p2.abs()).max(p3.abs()).max(p4.abs());
    if m >= r {
        return None;
    }
    let turn = 0.5 * (cross.signum() * dot - dot.signum() * cross); // d r / d(b.a)
    let (ux, uy, ma, mb) = if m == p1.abs() {
        let s = p1.signum();
        (s * c1, s * s1, s * p2, 0.0)
    } else if m == p2.abs() {
        let s = p2.signum();
        (-s * s1, s * c1, -s * p1, 0.0)
    } else if m == p3.abs() {
        let s = p3.signum();
        (s * c2, s * s2, 0.0, s * p4)
    } else {
        let s = p4.signum();
        (-s * s2, s * c2, 0.0, -s * p3)
    };
    Some((r - m, -ux, -uy, -turn - ma, turn - mb))
}

struct Field {
    w: f64,
    h: f64,
    sq: Vec<Sq>,
    free: Vec<usize>,
    slot: Vec<usize>,
    pairs: Vec<(usize, usize)>,
    built: Vec<Sq>,
    cs: Vec<(f64, f64)>,
}

fn trig(s: &Sq) -> (f64, f64) {
    if s.a == 0.0 { (0.0, 1.0) } else { s.a.sin_cos() }
}

const REACH: f64 = 1.62;

impl Field {
    fn new(p: &Pack, role: &[u8]) -> Field {
        let free: Vec<usize> = (0..p.sq.len()).filter(|&i| role[i] == FREE).collect();
        let mut slot = vec![usize::MAX; p.sq.len()];
        for (k, &i) in free.iter().enumerate() {
            slot[i] = k;
        }
        let mut f = Field { w: p.w + p.f, h: p.h + p.f, sq: p.sq.clone(), free, slot, pairs: vec![], built: vec![], cs: p.sq.iter().map(trig).collect() };
        f.list();
        f
    }
    /// The same layout with only the free squares near one of `at` free.
    fn part(&self, at: &[(f64, f64)], r: f64) -> Field {
        let mut slot = vec![usize::MAX; self.sq.len()];
        let free: Vec<usize> = self.free.iter().copied().filter(|&i| at.iter().any(|c| (self.sq[i].x - c.0).hypot(self.sq[i].y - c.1) < r)).collect();
        for (k, &i) in free.iter().enumerate() {
            slot[i] = k;
        }
        let mut f = Field { w: self.w, h: self.h, sq: self.sq.clone(), free, slot, pairs: vec![], built: vec![], cs: self.sq.iter().map(trig).collect() };
        f.pairs = self.pairs.iter().copied().filter(|&(i, j)| f.slot[i] != usize::MAX || f.slot[j] != usize::MAX).collect();
        f.built = f.sq.clone();
        f
    }
    fn list(&mut self) {
        self.pairs = near_pairs(&self.sq, REACH);
        self.pairs.retain(|&(i, j)| self.slot[i] != usize::MAX || self.slot[j] != usize::MAX);
        self.built = self.sq.clone();
    }
    fn stale(&self) -> bool {
        let lim = 0.5 * (REACH - 1.41422);
        self.free.iter().any(|&i| (self.sq[i].x - self.built[i].x).hypot(self.sq[i].y - self.built[i].y) > lim)
    }
    /// Sum of squared depths and its gradient; `each` receives the energy per square.
    fn energy(&mut self, g: &mut [f64], mut each: Option<&mut [f64]>) -> f64 {
        g.iter_mut().for_each(|v| *v = 0.0);
        for &i in &self.free {
            self.cs[i] = trig(&self.sq[i]);
        }
        let cs = &self.cs;
        let mut e = 0.0;
        for &(i, j) in &self.pairs {
            if let Some((d, bx, by, ga, gb)) = overlap(&self.sq[i], cs[i], &self.sq[j], cs[j]) {
                e += d * d;
                let t = 2.0 * d;
                if let Some(v) = each.as_deref_mut() {
                    v[i] += d * d;
                    v[j] += d * d;
                }
                let (a, b) = (self.slot[i], self.slot[j]);
                if a != usize::MAX {
                    g[3 * a] -= t * bx;
                    g[3 * a + 1] -= t * by;
                    g[3 * a + 2] += t * ga;
                }
                if b != usize::MAX {
                    g[3 * b] += t * bx;
                    g[3 * b + 1] += t * by;
                    g[3 * b + 2] += t * gb;
                }
            }
        }
        for (k, &i) in self.free.iter().enumerate() {
            let (s, (sn, c)) = (&self.sq[i], cs[i]);
            let r = 0.5 * (sn.abs() + c.abs());
            let dr = 0.5 * (sn.signum() * c - c.signum() * sn);
            for (d, ix, sign) in [(r - s.x, 0, -1.0), (s.x + r - self.w, 0, 1.0), (r - s.y, 1, -1.0), (s.y + r - self.h, 1, 1.0)] {
                if d > 0.0 {
                    e += d * d;
                    if let Some(v) = each.as_deref_mut() {
                        v[i] += d * d;
                    }
                    g[3 * k + ix] += 2.0 * d * sign;
                    g[3 * k + 2] += 2.0 * d * dr;
                }
            }
        }
        e
    }
    fn shift(&mut self, dir: &[f64], t: f64) {
        for (k, &i) in self.free.iter().enumerate() {
            let s = &mut self.sq[i];
            s.x += t * dir[3 * k];
            s.y += t * dir[3 * k + 1];
            s.a += t * dir[3 * k + 2];
        }
    }

    /// L-BFGS. Gives up early when the energy is not heading below `hope`.
    fn relax(&mut self, steps: usize, hope: f64) -> f64 {
        const M: usize = 8;
        let n = 3 * self.free.len();
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let (mut g, mut g2) = (vec![0.0; n], vec![0.0; n]);
        let mut e = self.energy(&mut g, None);
        let mut hist: std::collections::VecDeque<(Vec<f64>, Vec<f64>, f64)> = Default::default();
        let mut mark = e;
        for it in 0..steps {
            if e < 1e-17 {
                break;
            }
            if it % 40 == 39 {
                // The energy falls roughly geometrically; stop if the rest of the budget cannot reach the hope.
                let rate = e / mark;
                if rate > 0.97 || (e > hope && e * rate.powf((steps - it) as f64 / 40.0) > hope) {
                    break;
                }
                mark = e;
            }
            let mut d: Vec<f64> = g.iter().map(|v| -v).collect();
            let mut al = vec![];
            for (s, y, rho) in hist.iter().rev() {
                let a = rho * dot(s, &d);
                d.iter_mut().zip(y).for_each(|(v, y)| *v -= a * y);
                al.push(a);
            }
            let scale = hist.back().map_or(0.25, |(_, y, rho)| 1.0 / (rho * dot(y, y)));
            d.iter_mut().for_each(|v| *v *= scale);
            for ((s, y, rho), a) in hist.iter().zip(al.into_iter().rev()) {
                let b = rho * dot(y, &d);
                d.iter_mut().zip(s).for_each(|(v, s)| *v += (a - b) * s);
            }
            let big = d.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            if big > 0.1 {
                d.iter_mut().for_each(|v| *v *= 0.1 / big);
            }
            let slope = dot(&g, &d);
            if slope >= 0.0 {
                if hist.is_empty() {
                    break;
                }
                hist.clear();
                continue;
            }
            let (mut t, mut ok) = (1.0, false);
            for _ in 0..12 {
                self.shift(&d, t);
                if self.stale() {
                    self.list();
                }
                let e2 = self.energy(&mut g2, None);
                if e2 <= e + 1e-4 * t * slope {
                    e = e2;
                    ok = true;
                    break;
                }
                self.shift(&d, -t);
                t *= 0.4;
            }
            if !ok {
                if hist.is_empty() {
                    break;
                }
                hist.clear();
                self.energy(&mut g, None);
                continue;
            }
            let s: Vec<f64> = d.iter().map(|v| t * v).collect();
            let y: Vec<f64> = g2.iter().zip(&g).map(|(a, b)| a - b).collect();
            let sy = dot(&s, &y);
            if sy > 1e-30 {
                hist.push_back((s, y, 1.0 / sy));
                if hist.len() > M {
                    hist.pop_front();
                }
            }
            std::mem::swap(&mut g, &mut g2);
        }
        e
    }
}

/// Turn a packing so that its band runs from the top left to the bottom right, move the plain lattice squares
/// on either side into place and say which ones can be left out of the optimisation.
pub fn settle(p: &Pack) -> (Pack, Vec<u8>) {
    let w = p.w + p.f;
    let mirror = Pack { sq: p.sq.iter().map(|s| Sq { x: w - s.x, y: s.y, a: -s.a }).collect(), ..p.clone() };
    let mut best: Option<(usize, Pack, Vec<u8>)> = None;
    for mut q in [p.clone(), mirror] {
        let odd: Vec<Sq> = q.sq.iter().filter(|s| s.a.abs() > 0.012).copied().collect();
        let mut role = vec![FREE; q.sq.len()];
        let mut plain = 0;
        for (i, s) in q.sq.iter_mut().enumerate() {
            if s.a.abs() > 0.012 || odd.iter().any(|t| (t.x - s.x).hypot(t.y - s.y) < 1.75) {
                continue;
            }
            let low = !odd.iter().any(|t| t.x < s.x + 1.0 && t.y < s.y + 1.0);
            let high = !odd.iter().any(|t| t.x > s.x - 1.0 && t.y > s.y - 1.0);
            if low == high {
                continue;
            }
            let add = 0.5 + if low { 0.0 } else { q.f };
            *s = Sq { x: (s.x - 0.5 + 1e-9).floor() + add, y: (s.y - 0.5 + 1e-9).floor() + add, a: 0.0 };
            role[i] = if low { FIXED } else { RIDES };
            plain += 1;
        }
        if best.as_ref().map_or(true, |b| plain > b.0) {
            best = Some((plain, q, role));
        }
    }
    let (_, q, role) = best.unwrap_or_else(|| (0, p.clone(), vec![FREE; p.sq.len()]));
    (q, role)
}

/// The same layout in a box with another fraction: free squares are squeezed evenly.
fn squeeze(p: &Pack, role: &mut [u8], f: f64) -> Pack {
    let mut q = p.clone();
    let (sx, sy) = ((p.w + f - 1.0) / (p.w + p.f - 1.0), (p.h + f - 1.0) / (p.h + p.f - 1.0));
    for (s, r) in q.sq.iter_mut().zip(role.iter()) {
        match *r {
            FREE => (s.x, s.y) = (0.5 + (s.x - 0.5) * sx, 0.5 + (s.y - 0.5) * sy),
            RIDES => (s.x, s.y) = (s.x + f - p.f, s.y + f - p.f),
            _ => {}
        }
    }
    q.f = f;
    // The energy ignores pairs of plain squares and their walls, so any that clash must be free after all.
    for (i, j) in near_pairs(&q.sq, 1.4143) {
        if role[i] != FREE && role[j] != FREE && crate::geom::gap(&q.sq[i], &q.sq[j]) < -1e-9 {
            (role[i], role[j]) = (FREE, FREE);
        }
    }
    for (s, r) in q.sq.iter().zip(role.iter_mut()) {
        if s.x.min(s.y) < 0.5 - 1e-9 || s.x > q.w + f - 0.5 + 1e-9 || s.y > q.h + f - 0.5 + 1e-9 {
            *r = FREE;
        }
    }
    q
}

fn pick(e: &[f64], free: &[usize], rng: &mut Rng) -> usize {
    let tot: f64 = free.iter().map(|&i| e[i]).sum();
    let mut r = rng.f() * tot;
    for &i in free {
        r -= e[i];
        if r <= 0.0 && e[i] > 0.0 {
            return i;
        }
    }
    free[rng.below(free.len())]
}

/// One local move on the layout.
/// Returns the places it touched.
fn kick(fl: &mut Field, each: &[f64], rng: &mut Rng) -> Vec<(f64, f64)> {
    let c = if rng.f() < 0.6 { pick(each, &fl.free, rng) } else { fl.free[rng.below(fl.free.len())] };
    let at = fl.sq[c];
    let mut spots = vec![(at.x, at.y)];
    let near = |s: &Sq, r: f64| (s.x - at.x).hypot(s.y - at.y) < r;
    let r = 0.9 + 1.8 * rng.f();
    let amp = 0.03 + 0.3 * rng.f() * rng.f();
    let slot = fl.slot.clone();
    let free = |i: usize| slot[i] != usize::MAX;
    match rng.below(6) {
        0 | 1 => {
            // Take the square out and put it where it overlaps least.
            let far = rng.f() < 0.4;
            let mut best = (f64::MAX, at);
            for _ in 0..150 {
                let o = if far { fl.sq[fl.free[rng.below(fl.free.len())]] } else { at };
                let s = 0.9;
                let mut q = Sq { x: o.x + s * rng.gauss(), y: o.y + s * rng.gauss(), a: if rng.f() < 0.3 { 0.0 } else { o.a } };
                let e = half(q.a);
                q.x = q.x.clamp(e, fl.w - e);
                q.y = q.y.clamp(e, fl.h - e);
                if (q.x - at.x).hypot(q.y - at.y) < 0.35 {
                    continue;
                }
                let cq = q.a.sin_cos();
                let v: f64 = (0..fl.sq.len())
                    .filter(|&i| i != c && (fl.sq[i].x - q.x).abs() < 1.42 && (fl.sq[i].y - q.y).abs() < 1.42)
                    .filter_map(|i| overlap(&fl.sq[i], fl.sq[i].a.sin_cos(), &q, cq))
                    .map(|o| o.0 * o.0)
                    .sum();
                if v < best.0 {
                    best = (v, q);
                }
            }
            fl.sq[c] = best.1;
            spots.push((best.1.x, best.1.y));
        }
        2 => {
            let (n, co) = at.a.sin_cos();
            let (n, co) = if rng.f() < 0.5 { (n, co) } else { (co, -n) };
            let d = (0.1 + 0.9 * rng.f()) * if rng.f() < 0.5 { 1.0 } else { -1.0 };
            let (back, fore) = (if rng.f() < 0.5 { 0.3 } else { 30.0 }, 1.0 + 12.0 * rng.f());
            for i in 0..fl.sq.len() {
                let s = &mut fl.sq[i];
                let (dx, dy) = (s.x - at.x, s.y - at.y);
                let (along, across) = (dx * co + dy * n, dy * co - dx * n);
                if free(i) && across.abs() < 0.35 && along * d.signum() > -back && along.abs() < fore && fold(s.a - at.a).abs() < 0.1 {
                    s.x += d * co;
                    s.y += d * n;
                    spots.push((s.x, s.y));
                }
            }
        }
        3 => {
            let o = fl.sq[fl.free[rng.below(fl.free.len())]].a;
            let a = if rng.f() < 0.4 { 0.0 } else { o };
            for i in 0..fl.sq.len() {
                if free(i) && near(&fl.sq[i], r) {
                    fl.sq[i].a = a;
                }
            }
        }
        4 => {
            let t = 1.5 * amp * rng.gauss();
            let (n, co) = t.sin_cos();
            for i in 0..fl.sq.len() {
                if free(i) && near(&fl.sq[i], r) {
                    let s = &mut fl.sq[i];
                    let (dx, dy) = (s.x - at.x, s.y - at.y);
                    *s = Sq { x: at.x + dx * co - dy * n, y: at.y + dx * n + dy * co, a: s.a + t };
                }
            }
        }
        _ => {
            for i in 0..fl.sq.len() {
                if free(i) && near(&fl.sq[i], r) {
                    let s = &mut fl.sq[i];
                    s.x += amp * rng.gauss();
                    s.y += amp * rng.gauss();
                    s.a += amp * rng.gauss();
                }
            }
        }
    }
    for i in 0..fl.sq.len() {
        if free(i) {
            let e = half(fl.sq[i].a);
            fl.sq[i].x = fl.sq[i].x.clamp(e, fl.w - e);
            fl.sq[i].y = fl.sq[i].y.clamp(e, fl.h - e);
        }
    }
    fl.list();
    spots
}

/// Search from `p` (already in the box of the wanted fraction) until the overlap is gone or time is up.
/// Returns the final layout and energy, the energy after the first relaxation and the number of tries.
fn hunt(p: &Pack, role: &[u8], end: Instant, (allow, wide): (f64, f64), rng: &mut Rng) -> (Pack, f64, f64, (usize, usize)) {
    let mut fl = Field::new(p, role);
    let mut cur = fl.relax(400, f64::MAX);
    let first = cur;
    let mut at = fl.sq.clone();
    let mut best = (cur, at.clone());
    let mut g = vec![0.0; 3 * fl.free.len()];
    let mut each = vec![0.0; fl.sq.len()];
    fl.energy(&mut g, Some(&mut each));
    let (mut tries, mut idle, mut fulls) = (0, 0, 0);
    while cur > 1e-15 && Instant::now() < end {
        tries += 1;
        let spots = kick(&mut fl, &each, rng);
        let hope = cur * (1.0 + 0.15 * rng.f() * rng.f());
        // Settle the neighbourhood first; most tries are plainly worse already there.
        let mut sub = fl.part(&spots, 3.2);
        let mut sg = vec![0.0; 3 * sub.free.len()];
        let touched = |i: usize| sub.slot[i] != usize::MAX;
        let before: f64 = (0..at.len()).filter(|&i| touched(i)).map(|i| each[i]).sum();
        sub.energy(&mut sg, None);
        let after = sub.relax(80, f64::MAX);
        if after > before + allow * cur {
            fl.sq.clone_from(&at);
            fl.list();
            idle += 1;
            continue;
        }
        // Then a wider circle, and only then everything.
        if wide > 0.0 {
            fl.sq.clone_from(&sub.sq);
            fl.list();
            let mut mid = fl.part(&spots, wide);
            let before: f64 = (0..at.len()).filter(|&i| mid.slot[i] != usize::MAX).map(|i| each[i]).sum();
            let after = mid.relax(100, f64::MAX);
            if after > before + 0.3 * allow * cur {
                fl.sq.clone_from(&at);
                fl.list();
                idle += 1;
                continue;
            }
            sub = mid;
        }
        fulls += 1;
        fl.sq.clone_from(&sub.sq);
        fl.list();
        let e = fl.relax(300, hope);
        if e < hope {
            cur = e;
            at.clone_from(&fl.sq);
            each.iter_mut().for_each(|v| *v = 0.0);
            fl.energy(&mut g, Some(&mut each));
            if e < 0.995 * best.0 {
                best = (e, at.clone());
                idle = 0;
            }
        } else {
            fl.sq.clone_from(&at);
            fl.list();
            idle += 1;
            if idle > 3000 {
                (cur, at) = best.clone();
                fl.sq.clone_from(&at);
                fl.list();
                idle = 0;
            }
        }
    }
    let mut q = p.clone();
    q.sq = best.1;
    q.sq.iter_mut().zip(role).filter(|(_, r)| **r == FREE).for_each(|(s, _)| s.a = fold(s.a));
    (q, best.0, first, (tries, fulls))
}

/// Unfinished layouts of a puzzle, on disk: the side each would need, judged by its energy at a smaller one.
struct Pool {
    dir: PathBuf,
}

const SLOTS: usize = 5;

struct Entry {
    score: f64,
    p: Pack,
    from: String,
}

impl Pool {
    fn path(&self, n: usize, slot: usize) -> PathBuf {
        self.dir.join(format!("{n:04}_{slot}.txt"))
    }
    fn load(&self, n: usize) -> Vec<Option<Entry>> {
        (0..SLOTS)
            .map(|s| {
                let (head, sq) = crate::bank::read(&self.path(n, s))?;
                let v: Vec<&str> = head.splitn(3, ' ').collect();
                let k = base(n) as f64;
                let p = Pack { w: k, h: k, f: v.get(1)?.parse().ok()?, keep: (false, false), sq };
                (p.sq.len() == n).then(|| Entry { score: v[0].parse().unwrap_or(9.0), p, from: v.get(2).unwrap_or(&"").to_string() })
            })
            .collect()
    }
    fn save(&self, n: usize, slot: usize, e: &Entry) {
        crate::bank::write(&self.path(n, slot), &format!("{:?} {:?} {}", e.score, e.p.f, e.from), &e.p.sq);
    }
}

/// The side a layout would need, from its energy at fraction f: overlaps grow in proportion to the squeeze,
/// and jammed packings have an energy of about twice the square of it.
fn needs(f: f64, e: f64) -> f64 {
    f + (0.5 * e).sqrt()
}

/// The most promising of many fresh starts for puzzle n at fraction f.
fn fresh(b: &Bank, lib: &Library, n: usize, f: f64, cur: f64, end: Instant, a: &Setup, rng: &mut Rng) -> Option<(Pack, Vec<u8>, String)> {
    let k = base(n);
    let d = n - k * k;
    let mut best: Option<(f64, Pack, Vec<u8>, String)> = None;
    let mut made = 0;
    let mut consider = |p: Pack, mut role: Vec<u8>, from: &dyn Fn() -> String| {
        let p = squeeze(&p, &mut role, f);
        let mut fl = Field::new(&p, &role);
        let e = fl.relax(120, f64::MAX);
        if best.as_ref().map_or(true, |x| e < x.0) {
            best = Some((e, Pack { sq: fl.sq, ..p }, role, from()));
        }
    };
    let way = rng.f();
    if way < a.stretch {
        let mut packs = HashMap::new();
        for _ in 0..40 * a.starts {
            if Instant::now() > end || packs.len() > 40 {
                break;
            }
            let Some((p, m)) = stretched(b, &mut packs, k, d, cur, a.down, rng) else { continue };
            let (mut p, mut role) = settle(&p);
            if p.sq.len() > n {
                crate::pair::thin(&mut p, &mut role, n);
            }
            made += 1;
            consider(p, role, &|| format!("{m} stretched"));
            if made >= a.starts {
                break;
            }
        }
    } else if way < a.stretch + a.from_next && d + 1 < 2 * k + 1 && b.side(n + 1) < k as f64 + 0.99999 {
        let more = if rng.f() < 0.25 && d + 2 < 2 * k + 1 && b.side(n + 2) < k as f64 + 0.99999 { 2 } else { 1 };
        let (p, role) = settle(&puzzle(b, n + more));
        let tilted: Vec<usize> = (0..n + more).filter(|&i| p.sq[i].a.abs() > 1e-7).collect();
        if tilted.len() <= more {
            return None;
        }
        for _ in 0..a.starts {
            if Instant::now() > end {
                break;
            }
            let (mut p, mut role) = (p.clone(), role.clone());
            for _ in 0..more {
                let i = loop {
                    let i = tilted[rng.below(tilted.len())];
                    if i < p.sq.len() && role[i] == FREE {
                        break i;
                    }
                };
                p.sq.swap_remove(i);
                role.swap_remove(i);
            }
            consider(p, role, &|| format!("{} minus {more}", n + more));
        }
    } else {
        let all = crate::pair::joints(lib, k, d, cur + a.reach);
        if all.is_empty() {
            return None;
        }
        for _ in 0..a.starts {
            if Instant::now() > end {
                break;
            }
            let j = all[rng.below(all.len())];
            if let Some((p, role)) = crate::pair::assemble(&j, k, n, cur, rng.next()) {
                consider(p, role, &|| format!("joint {j}"));
            }
        }
    }
    best.map(|x| (x.1, x.2, x.3))
}

/// Insert (`up`) or remove one unit of height at a random level. Inserting repeats the squares whose centres
/// lie in a strip of height 1, so every old contact survives and only the copies clash, by about 1 - cos(tilt)
/// per bar. A strip through a ribbon holds up to one square more than the box is wide, which is the gain.
fn level(sq: &[Sq], up: bool, rng: &mut Rng) -> Vec<Sq> {
    let c = sq[rng.below(sq.len())].y + if rng.f() < 0.5 { -1e-7 } else { 1e-7 };
    let mut out = Vec::with_capacity(sq.len() + 40);
    for s in sq {
        let hi = Sq { y: s.y + 1.0, ..*s };
        let lo = Sq { y: s.y - 1.0, ..*s };
        match (up, s.y > c, s.y > c + 1.0) {
            (_, false, _) => out.push(*s),
            (true, _, true) => out.push(hi),
            (true, _, false) => out.extend([*s, hi]),
            (false, _, true) => out.push(lo),
            (false, _, false) => {}
        }
    }
    out
}

/// A start for n = k*k + d from a packing of a neighbouring box, or None if the count does not come out.
fn stretched(b: &Bank, packs: &mut HashMap<usize, Pack>, k: usize, d: usize, cur: f64, down: f64, rng: &mut Rng) -> Option<(Pack, usize)> {
    let up = rng.f() >= down;
    let by = if rng.f() < 0.7 { 1 } else { 2 + rng.below(2) };
    let k1 = if up { k.checked_sub(by)? } else { k + by };
    let d1 = if up { (d + 1).checked_sub(rng.below(2 * by + 2))? } else { (d + rng.below(3)).checked_sub(1)? };
    let m = k1 * k1 + d1;
    if d1 == 0 || d1 > 2 * k1 || m > 1000 || k1 < 4 || b.side(m) - k1 as f64 > cur + 0.002 {
        return None;
    }
    let p = packs.entry(m).or_insert_with(|| puzzle(b, m));
    let mut sq = p.sq.clone();
    let f = p.f;
    let flip = |v: &mut Vec<Sq>| v.iter_mut().for_each(|s| *s = Sq { x: s.y, y: s.x, a: fold(std::f64::consts::FRAC_PI_2 - s.a) });
    for _ in 0..by {
        sq = level(&sq, up, rng);
        flip(&mut sq);
        sq = level(&sq, up, rng);
        flip(&mut sq);
    }
    let n = k * k + d;
    if sq.len() < n || sq.len() > n + 3 {
        return None;
    }
    let side = k as f64;
    Some((Pack { w: side, h: side, f, keep: (false, false), sq }, m))
}

struct Setup {
    stretch: f64,
    /// Share of stretched starts that come from a larger box, by removing a strip.
    down: f64,
    from_next: f64,
    reach: f64,
    starts: usize,
}

pub fn run(b: &Bank, a: &Args, crew: &Crew) {
    let (lo, hi) = a.range();
    let slice = Duration::from_secs_f64(a.get("round", 60.0));
    let allow = a.get("allow", 3.0);
    let wide = a.get("wide", 0.0);
    let set = Setup { down: a.get("down", 0.25), stretch: a.get("stretch", 0.6), from_next: a.get("next", 0.3), reach: a.get("reach", 0.02), starts: a.get("starts", 200) };
    let verbose = a.get("verbose", 0) == 1;
    let lib = Library::load(&a.text("library").map_or_else(|| Bank { dir: b.dir.clone() }, Bank::open));
    let pool = Pool { dir: b.dir.join("pool") };
    std::fs::create_dir_all(&pool.dir).expect("state dir");
    let start = Instant::now();
    let now = fractions(b);
    let every = a.get("every", 1);
    let only: Option<Vec<usize>> = a.text("list").map(|f| std::fs::read_to_string(f).expect("--list FILE").split(|c: char| !c.is_ascii_digit()).filter_map(|x| x.parse().ok()).collect());
    let mut ns: Vec<usize> = (lo..=hi).filter(|&n| now[n] < 0.99999 && base(n) * base(n) != n && base(n) >= 5).step_by(every).collect();
    if let Some(l) = &only {
        // In the order of the list, so that the most promising sizes go first.
        ns = l.iter().copied().filter(|n| ns.contains(n)).collect();
    }
    let busy: Vec<Mutex<()>> = (0..=1000).map(|_| Mutex::new(())).collect();
    let first_pass = a.get("pass", 1) == 1;
    // For each puzzle: distance of its best unfinished layout from the record, and rounds spent.
    let rank = Mutex::new((0..=1000).map(|n| (if ns.contains(&n) { pool.load(n).iter().flatten().map(|e| e.score - now[n]).fold(3e-3, f64::min) } else { 9.0 }, 0.0)).collect::<Vec<(f64, f64)>>());
    let tally = Mutex::new((0usize, 0usize, 0.0));
    crew.run(usize::MAX, |task, rng| {
        // Every puzzle once, then half at random and half where an unfinished layout is closest to a record,
        // with a discount for puzzles that have had their share.
        let n = if first_pass && task < ns.len() {
            ns[task]
        } else if rng.f() < 0.5 {
            ns[rng.below(ns.len())]
        } else {
            let r = rank.lock().unwrap();
            (0..8).map(|_| ns[rng.below(ns.len())]).min_by(|&x, &y| (r[x].0 + 3e-4 * r[x].1).total_cmp(&(r[y].0 + 3e-4 * r[y].1))).unwrap()
        };
        let Ok(_own) = busy[n].try_lock() else { return };
        let k = base(n);
        let cur = b.side(n) - k as f64;
        let f = cur - 10f64.powf(-3.3 + 0.8 * rng.f());
        let end = (Instant::now() + slice).min(crew.end);
        let mut entries = pool.load(n);
        let full: Vec<usize> = (0..SLOTS).filter(|&s| entries[s].is_some()).collect();
        let (slot, had, p, role, from);
        if full.len() < 2 || rng.f() < 0.5 {
            let Some(x) = fresh(b, &lib, n, f, cur, end, &set, rng) else { return };
            (p, role, from) = x;
            // Take a free slot, else challenge the worst.
            slot = (0..SLOTS).find(|s| entries[*s].is_none()).unwrap_or_else(|| {
                (0..SLOTS).max_by(|&x, &y| entries[x].as_ref().unwrap().score.total_cmp(&entries[y].as_ref().unwrap().score)).unwrap()
            });
            had = f64::MAX;
        } else {
            slot = full[rng.below(full.len())];
            let e = entries[slot].take().unwrap();
            let (q, mut r) = settle(&e.p);
            p = squeeze(&q, &mut r, f);
            (role, from, had) = (r, e.from, e.score);
        }
        let (q, e, first, tries) = hunt(&p, &role, (Instant::now() + slice).min(crew.end), (allow, wide), rng);
        let mut score = needs(f, e);
        let (mut q, mut note, mut dl) = (q, String::new(), 0.0);
        if score < cur + 4e-4 {
            // Close enough for the exact answer, which replaces the estimate.
            let z = quench_roles(&q, Some(&role), &Opts { start: 0.01, stop: 1e-7, max_steps: 40, target: f64::MAX });
            let mut z = quench(&z, &Opts { start: 0.003, stop: 1e-10, max_steps: 40, target: f64::MAX });
            z.harden();
            note = format!(" LP {:+.6}", z.f - cur);
            score = z.f;
            dl = b.offer(n, &z, &format!("force, {from}"));
            q = z;
        }
        let old = if had < f64::MAX { had } else { entries[slot].as_ref().map_or(f64::MAX, |x| x.score) };
        if score < old {
            pool.save(n, slot, &Entry { score, p: q.clone(), from: from.clone() });
        }
        {
            let mut r = rank.lock().unwrap();
            // After a record the neighbours of the new packing deserve a fresh look too.
            r[n] = if dl > 0.0 { (0.0, 0.0) } else { (r[n].0.min(score - cur).max(0.0), r[n].1 + 1.0) };
            if dl > 0.0 {
                for m in [n + 2 * k + 2, n + 2 * k + 3, n.saturating_sub(1)] {
                    if m <= 1000 && m > 0 {
                        r[m].1 = 0.0;
                        r[m].0 = r[m].0.min(1e-3);
                    }
                }
            }
        }
        let mut t = tally.lock().unwrap();
        *t = (t.0 + tries.0, t.1 + (dl > 0.0) as usize, t.2 + dl / (n as f64).sqrt());
        if verbose || dl > 1e-9 {
            println!(
                "{:.0}s n {n} ({k}+{}) {cur:.6} [{from}] slot {slot}: {:+.5} -> {:+.5}, {tries:?} tries{note}{}",
                start.elapsed().as_secs_f64(), n - k * k, needs(f, first) - cur, score - cur, if dl > 0.0 { format!(" BETTER by {dl:.2e}") } else { String::new() }
            );
        }
    });
    let t = tally.into_inner().unwrap();
    println!("{} tries, {} better, score -{:.9}, now {:.10}", t.0, t.1, t.2, b.score());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gradient_matches_differences() {
        let mut rng = Rng(5);
        let sq: Vec<Sq> = (0..12).map(|_| Sq { x: 0.4 + 2.5 * rng.f(), y: 0.4 + 2.5 * rng.f(), a: rng.f() - 0.5 }).collect();
        let p = Pack { w: 3.0, h: 3.0, f: 0.2, keep: (false, false), sq };
        let mut fl = Field::new(&p, &[FREE; 12]);
        let mut g = vec![0.0; 36];
        fl.energy(&mut g, None);
        let mut scrap = vec![0.0; 36];
        for v in 0..36 {
            let mut d = vec![0.0; 36];
            d[v] = 1.0;
            fl.shift(&d, 1e-6);
            let up = fl.energy(&mut scrap, None);
            fl.shift(&d, -2e-6);
            let down = fl.energy(&mut scrap, None);
            fl.shift(&d, 1e-6);
            assert!(((up - down) / 2e-6 - g[v]).abs() < 1e-5, "{v}: {} {}", (up - down) / 2e-6, g[v]);
        }
    }

    #[test]
    fn settling_never_hides_an_overlap() {
        // A tilted square in the middle and two plain ones on top of each other in the corner.
        let mut sq: Vec<Sq> = vec![Sq { x: 4.5, y: 4.5, a: 0.6 }];
        sq.extend([(0.5, 0.5), (0.6, 0.5), (8.4, 8.4)].map(|(x, y)| Sq { x, y, a: 0.0 }));
        let (q, mut role) = settle(&Pack { w: 9.0, h: 9.0, f: 0.1, keep: (false, false), sq });
        let q = squeeze(&q, &mut role, 0.2);
        let e = Field::new(&q, &role).energy(&mut vec![0.0; 12], None);
        assert!(e > 0.5, "{e} {role:?}");
    }

    #[test]
    fn finds_five_squares() {
        let mut rng = Rng(3);
        let sq = (0..5).map(|_| Sq { x: 0.7 + 1.3 * rng.f(), y: 0.7 + 1.3 * rng.f(), a: 0.4 * rng.f() }).collect();
        let p = Pack { w: 2.0, h: 2.0, f: 0.72, keep: (false, false), sq };
        let (_, e, _, _) = hunt(&p, &[FREE; 5], Instant::now() + Duration::from_secs(20), (1.0, 0.0), &mut rng);
        assert!(e < 1e-12, "{e}");
    }
}

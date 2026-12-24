//! Finding another way to produce a value.
//!
//! `x` and the values that exist only for it (its private cone) are taken out; K is what remains. A *plan* is a list
//! of values, each one instruction away from K and the earlier ones, after which `x` is one instruction away. The
//! search looks at all plans with one or two new values, then at longer plans of the form `x = P +- R` where `P` is
//! `w`, `w op k` or `A * B` with `w, A, B` one instruction away from K and as close to `x` as possible, and the small
//! remainder `R` is cheap. For the large, random targets this near-miss form is what still finds something.
//! Near misses, and the counting trick in `four_sums`, were published by fleongg ("slow cooling engine",
//! Apache-2.0); this is an independent implementation.

use crate::pairs::hash;
use crate::rng::Rng;
use crate::state::{Dv, State, NONE};

/// Values at most one instruction away from V, sorted, with an index over exponent and 8 mantissa bits.
#[derive(Default)]
pub struct Near {
    pub v: Vec<u64>,
    idx: Vec<u32>,
    pub quotients: Vec<u64>,
    pub age: usize,
    scale: f64,
}

#[inline(always)]
fn bucket(x: u64) -> usize {
    let e = 63 - x.leading_zeros();
    ((e as usize) << 8) | ((x << (63 - e)) >> 55 & 255) as usize
}

impl Near {
    pub fn fill(&mut self, s: &State) {
        self.age = 0;
        if self.scale == 0.0 {
            self.scale = 1.0;
        }
        let mut raw: Vec<u64> = Vec::with_capacity(s.pairs.used + s.av.len());
        s.pairs.for_each(|v| raw.push(v));
        raw.extend(s.av.iter().map(|d| d.v).filter(|&v| !s.pairs.has(v)));
        self.idx.clear();
        self.idx.resize((64 << 8) + 2, 0);
        for &x in &raw {
            self.idx[bucket(x) + 1] += 1;
        }
        for i in 1..self.idx.len() {
            self.idx[i] += self.idx[i - 1];
        }
        let mut at = self.idx.clone();
        self.v.resize(raw.len(), 0);
        for &x in &raw {
            let b = bucket(x);
            self.v[at[b] as usize] = x;
            at[b] += 1;
        }
        for w in self.idx.windows(2) {
            if w[1] - w[0] > 1 {
                self.v[w[0] as usize..w[1] as usize].sort_unstable();
            }
        }
        self.quotients.clear();
        for d in s.av.iter().filter(|d| d.v > 1) {
            for e in &s.av {
                if e.v > d.v {
                    if let Some(q) = d.div(e.v) {
                        if s.look(q) == NONE {
                            self.quotients.push(q);
                        }
                    }
                }
            }
        }
        self.quotients.sort_unstable();
        self.quotients.dedup();
    }
    /// First index with a value `>= y`.
    #[inline]
    fn lower(&self, y: u64) -> usize {
        let b = bucket(y.max(1));
        let (lo, hi) = (self.idx[b] as usize, self.idx[b + 1] as usize);
        lo + self.v[lo..hi].partition_point(|&v| v < y)
    }
}

pub const MAX_PLAN: usize = 8;

#[derive(Clone, Copy, Default, Debug)]
pub struct Plan {
    pub v: [u64; MAX_PLAN],
    pub n: usize,
    /// New values minus the values of the private cone it makes unnecessary.
    pub net: i32,
    pub near: bool,
}

/// Every `w` such that `x` can be produced from `w` and the value of `d`.
#[inline(always)]
pub fn inverses(x: u64, d: &Dv, limit: u64, mut f: impl FnMut(u64)) {
    let v = d.v;
    if x > v {
        f(x - v);
    } else if v > x {
        f(v - x);
        if v % x == 0 {
            f(v / x);
        }
    }
    if x <= limit - v {
        f(x + v);
    }
    if v > 1 {
        if let Some(q) = d.div(x) {
            f(q);
        }
        if x <= d.lim {
            f(x * v);
        }
    }
}

/// `x = p +- r`; `p` follows from the new values `a` and `b` (0 for none) or, with `cost` 1, is one step from K.
#[derive(Clone, Copy)]
struct Miss {
    r: u64,
    p: u64,
    a: u64,
    b: u64,
    cost: usize,
}

pub struct Finder<'s, 'p> {
    pub s: &'s State<'p>,
    pub kv: &'s [Dv],
    pub inside: &'s [bool],
    pub x: u64,
    /// Size of the private cone and the most new values allowed.
    pub cone: usize,
    pub max_new: usize,
    pub best: Option<Plan>,
    /// The members of V that are not in K.
    out: Vec<Dv>,
    ties: usize,
    near_phase: bool,
}

impl<'s, 'p> Finder<'s, 'p> {
    pub fn new(s: &'s State<'p>, kv: &'s [Dv], inside: &'s [bool], x: u64, cone: usize, max_new: usize) -> Self {
        let out = s.al.iter().zip(&s.av).filter(|(&y, _)| !inside[y as usize]).map(|(_, d)| *d).collect();
        Finder { s, kv, inside, x, cone, max_new, best: None, out, ties: 0, near_phase: false }
    }
    /// Is `v` in K?
    #[inline(always)]
    fn has(&self, v: u64) -> bool {
        let y = self.s.look(v);
        y != NONE && self.inside[y as usize]
    }
    fn derivable(&self, v: u64) -> bool {
        if v == 1 {
            return true;
        }
        let mut ok = false;
        for d in self.kv {
            inverses(v, d, self.s.limit, |w| ok |= self.has(w));
            if ok {
                return true;
            }
        }
        false
    }
    /// Is `w` one instruction away from K? The table counts pairs of V; those with somebody outside K are taken off.
    #[inline(always)]
    fn one_step(&self, w: u64) -> bool {
        self.s.pairs.has(w) && self.still_there(w)
    }
    fn still_there(&self, w: u64) -> bool {
        let mut n = self.s.pairs.count(w) as i32;
        for d in &self.out {
            // pairs {d, y} with result w
            inverses(w, d, self.s.limit, |y| n -= (self.s.look(y) != NONE) as i32);
        }
        n > 0
    }

    /// Can the plan really be carried out? A last exact check; almost everything offered passes.
    fn works(&self, plan: &[u64]) -> bool {
        let mut done = [false; MAX_PLAN];
        let mut left = plan.len();
        let mut first = true;
        while left > 0 {
            let before = left;
            for (i, &v) in plan.iter().enumerate() {
                if done[i] {
                    continue;
                }
                let mut ok = first && self.derivable(v);
                for (j, &w) in plan.iter().enumerate() {
                    if done[j] && !ok {
                        let d = Dv::new(w, self.s.limit);
                        inverses(v, &d, self.s.limit, |u| ok |= self.has(u) || plan.iter().zip(&done).any(|(&p, &d)| d && p == u));
                    }
                }
                if ok {
                    done[i] = true;
                    left -= 1;
                }
            }
            if left == before {
                return false;
            }
            first = false;
        }
        true
    }

    fn offer(&mut self, plan: &[u64], rng: &mut Rng) {
        let (mut new, mut kept) = (0, 0);
        for &v in plan {
            if v == self.x {
                return;
            }
            let y = self.s.look(v);
            if y == NONE {
                new += 1;
            } else if self.s.gone[y as usize] {
                kept += 1;
            }
            // Anything else in V but not in K hangs on x now; making it another way turns the dependence round for free.
        }
        if new > self.max_new || (new == 0 && kept >= self.cone) {
            return;
        }
        let net = new as i32 - (self.cone as i32 - kept as i32);
        if net > self.max_new as i32 - self.cone as i32 {
            return;
        }
        match &self.best {
            Some(b) if net > b.net => return,
            Some(b) if net == b.net => {
                self.ties += 1;
                if rng.below(self.ties) != 0 {
                    return;
                }
            }
            _ => {}
        }
        if !self.works(plan) {
            return;
        }
        if self.best.is_none_or(|b| net < b.net) {
            self.ties = 1;
        }
        let mut v = [0; MAX_PLAN];
        v[..plan.len()].copy_from_slice(plan);
        self.best = Some(Plan { v, n: plan.len(), net, near: self.near_phase });
    }

    fn offer2(&mut self, a: u64, b: u64, rng: &mut Rng) {
        if a != 0 && b != 0 && a != b && a <= self.s.limit && b <= self.s.limit && !self.has(a) && !self.has(b) {
            self.offer(&[a, b], rng);
        }
    }

    /// Plans with one new value, and those with two unless one was enough.
    pub fn short_plans(&mut self, near: &Near, rng: &mut Rng) {
        let (x, limit) = (self.x, self.s.limit);
        let mut firsts: Vec<u64> = Vec::with_capacity(4 * self.kv.len());
        let mut multiplicative: Vec<u64> = vec![];
        for d in self.kv {
            inverses(x, d, limit, |w| {
                if x.abs_diff(d.v) == w || x + d.v == w {
                    firsts.push(w)
                } else {
                    multiplicative.push(w)
                }
            });
        }
        let additive = firsts.len();
        firsts.extend(&multiplicative);
        let mut open = vec![true; firsts.len()];
        for (i, &w) in firsts.iter().enumerate() {
            if w == x {
                open[i] = false;
            } else if self.has(w) {
                self.offer(&[], rng);
                return;
            } else if self.one_step(w) {
                open[i] = false;
                self.offer(&[w], rng);
            }
        }
        if self.best.is_some_and(|b| b.net <= 1 - self.cone as i32) || self.max_new < 2 {
            return;
        }
        self.four_sums(rng);
        self.product_and_step(near, rng);
        // x = u op k, u = w op' k': a product or quotient is involved somewhere
        for (i, &u) in firsts.iter().enumerate() {
            if !open[i] {
                continue;
            }
            for d in self.kv {
                if d.v < 2 {
                    continue;
                }
                if let Some(w) = d.div(u) {
                    if w > 1 && self.one_step(w) {
                        self.offer2(w, u, rng);
                    }
                }
                if u <= d.lim && self.one_step(u * d.v) {
                    self.offer2(u * d.v, u, rng);
                }
            }
            if i >= additive {
                for d in self.kv {
                    let w = u.abs_diff(d.v);
                    if w > 0 && self.one_step(w) {
                        self.offer2(w, u, rng);
                    }
                    if u <= limit - d.v && self.one_step(u + d.v) {
                        self.offer2(u + d.v, u, rng);
                    }
                }
            }
        }
    }

    /// `x + a + b + c + d = 0` for four signed values of K. Two of the four fall in the same class of indices modulo
    /// 3, so only pairs within a class are probed; a solution is then offered in all its groupings.
    fn four_sums(&mut self, rng: &mut Rng) {
        let n = self.kv.len();
        let (x, hx, s) = (self.x as i64, hash(self.x), self.s);
        let mut hits: Vec<(i64, i64)> = vec![];
        for i in 0..n {
            let (a, ha) = (self.kv[i].v as i64, self.kv[i].hash);
            // The hash is linear, so the hash of a sum is the sum of the hashes.
            let (p, hp, m, hm) = (x + a, hx.wrapping_add(ha), x - a, hx.wrapping_sub(ha));
            let mut probe = |z: i64, h: u64, sa: i64, sb: i64| {
                let (z, h) = if z < 0 { (-z, h.wrapping_neg()) } else { (z, h) };
                if s.pairs.maybe(h) && z as u64 <= s.limit && self.one_step(z as u64) {
                    hits.push((sa, sb));
                }
            };
            for j in (i..n).step_by(3) {
                let (b, hb) = (self.kv[j].v as i64, self.kv[j].hash);
                probe(p + b, hp.wrapping_add(hb), a, b);
                probe(m - b, hm.wrapping_sub(hb), -a, -b);
                if i != j {
                    probe(p - b, hp.wrapping_sub(hb), a, -b);
                    probe(m + b, hm.wrapping_add(hb), -a, b);
                }
            }
        }
        for (i, &(a, b)) in hits.iter().enumerate() {
            let z = x + a + b;
            if hits.len() > 48 && rng.below(hits.len() - i) >= 48 {
                let (rest, near) = (z.unsigned_abs(), [a + b, x + a, x + b][rng.below(3)].unsigned_abs());
                self.offer2(rest, near, rng);
                continue;
            }
            for k in 0..n {
                let c = self.kv[k].v as i64;
                for c in [c, -c] {
                    let d = -(z + c);
                    if d != 0 && self.has(d.unsigned_abs()) {
                        self.groupings(&[a, b, c, d], rng);
                    }
                }
            }
        }
    }
    fn groupings(&mut self, t: &[i64; 4], rng: &mut Rng) {
        let x = self.x as i64;
        for i in 0..4 {
            for j in 0..i {
                // the pair (i, j) is added up first, or taken from x first
                let z = (t[i] + t[j]).unsigned_abs();
                let rest = (x + t[i] + t[j]).unsigned_abs();
                self.offer2(z, rest, rng);
                self.offer2(rest, (x + t[i]).unsigned_abs(), rng);
                self.offer2(rest, (x + t[j]).unsigned_abs(), rng);
            }
        }
    }

    /// `x = p +- w` with `p` a product or quotient of two values of K and `w` one instruction away; `x = (w*x) / w`.
    fn product_and_step(&mut self, near: &Near, rng: &mut Rng) {
        let n = self.kv.len();
        for i in 0..n {
            let d = self.kv[i];
            if d.v < 2 {
                continue;
            }
            for j in i..n {
                let b = self.kv[j].v;
                if b > 1 && b <= d.lim {
                    self.around(d.v * b, rng);
                }
            }
        }
        for &q in &near.quotients {
            self.around(q, rng);
        }
        self.around(1, rng);
        let room = self.s.limit / self.x;
        if room > 1 {
            for &w in &near.v[near.lower(2)..near.lower(room + 1)] {
                if self.one_step(w * self.x) && !self.has(w) && self.one_step(w) {
                    self.offer2(w, w * self.x, rng);
                }
            }
        }
    }
    #[inline(always)]
    fn around(&mut self, p: u64, rng: &mut Rng) {
        let w = self.x.abs_diff(p);
        if w > 0 && self.one_step(w) {
            self.around_hit(p, self.x as i64 - p as i64, rng);
        }
        if p <= self.s.limit - self.x && self.one_step(self.x + p) {
            self.around_hit(p, (self.x + p) as i64, rng);
        }
    }
    #[cold]
    fn around_hit(&mut self, p: u64, z: i64, rng: &mut Rng) {
        if self.has(p) {
            return;
        }
        self.offer2(p, z.unsigned_abs(), rng);
        // z = c + d additively: also x = (p +- c) +- d
        for k in 0..self.kv.len() {
            let c = self.kv[k].v as i64;
            for sc in [c, -c] {
                let d = z - sc;
                if d != 0 && self.has(d.unsigned_abs()) {
                    self.offer2(p, (self.x as i64 - sc).unsigned_abs(), rng);
                }
            }
        }
    }

    // ---- near misses

    /// A value one step from K from which `v` is one more step away.
    fn two_steps(&self, v: u64, rng: &mut Rng) -> Option<u64> {
        let n = self.kv.len();
        let off = rng.below(n);
        for i in 0..n {
            let mut r = None;
            let d = &self.kv[if i + off < n { i + off } else { i + off - n }];
            inverses(v, d, self.s.limit, |w| {
                if r.is_none() && w != v && self.one_step(w) {
                    r = Some(w);
                }
            });
            if r.is_some() {
                return r;
            }
        }
        None
    }

    fn finish(&mut self, m: Miss, rng: &mut Rng) {
        let mut plan = [0; MAX_PLAN];
        let mut n = 0;
        for v in [m.a, m.b] {
            if v != 0 && !self.has(v) && !plan[..n].contains(&v) {
                if !self.one_step(v) {
                    return;
                }
                plan[n] = v;
                n += 1;
            }
        }
        if m.cost == 1 && !self.one_step(m.p) {
            return;
        }
        let parts = n;
        let r = m.r;
        if r != 0 {
            plan[n] = m.p;
            n += 1;
        }
        if r == 0 || r == m.a || r == m.b || self.has(r) {
            self.offer(&plan[..n], rng);
            return;
        }
        plan[n] = r;
        let mut cheap = self.one_step(r);
        for i in 0..parts {
            if !cheap {
                let d = Dv::new(plan[i], self.s.limit);
                inverses(r, &d, self.s.limit, |w| cheap |= self.has(w) || plan[..parts].contains(&w));
            }
        }
        if cheap {
            self.offer(&plan[..n + 1], rng);
        } else if n + 2 <= self.max_new {
            if let Some(w) = self.two_steps(r, rng) {
                plan[n] = w;
                plan[n + 1] = r;
                self.offer(&plan[..n + 2], rng);
            }
        }
    }
    fn finish_nearest(&mut self, list: &mut Vec<Miss>, keep: usize, rng: &mut Rng) {
        if list.len() > keep {
            list.select_nth_unstable_by_key(keep, |m| m.r);
            list.truncate(keep);
        }
        for m in list.drain(..) {
            self.finish(m, rng);
        }
    }
    fn enough(&self, new: usize) -> bool {
        self.best.is_some_and(|b| b.net <= new as i32 - self.cone as i32)
    }

    pub fn near_plans(&mut self, near: &mut Near, keep: usize, rng: &mut Rng) {
        let (x, limit) = (self.x, self.s.limit);
        let (v, len) = (&near.v[..], near.v.len());
        if len < 64 {
            return;
        }
        self.near_phase = true;
        let mut list: Vec<Miss> = vec![];
        let i = near.lower(x);
        for &p in &v[i.saturating_sub(24)..(i + 24).min(len)] {
            if p != x && !self.has(p) {
                list.push(Miss { r: x.abs_diff(p), p, a: 0, b: 0, cost: 1 });
            }
        }
        self.finish_nearest(&mut list, 32, rng);
        if self.max_new < 2 {
            return;
        }
        // p = w op k
        for d in self.kv {
            let k = d.v;
            let mut take = |y: u64, below: usize, above: usize, f: &dyn Fn(u64) -> u64| {
                let j = near.lower(y);
                for &w in &v[j.saturating_sub(below)..(j + above).min(len)] {
                    let p = f(w);
                    if p != 0 && p <= limit && p != x {
                        list.push(Miss { r: p.abs_diff(x), p, a: w, b: 0, cost: 2 });
                    }
                }
            };
            if x > k {
                take(x - k, 1, 1, &|w| w + k);
            }
            if x <= limit - k {
                take(x + k, 1, 1, &|w| w.saturating_sub(k));
            }
            if k > 1 && x / k >= 2 {
                take(x / k, 2, 3, &|w| if w <= d.lim { w * k } else { 0 });
            }
        }
        self.finish_nearest(&mut list, keep * 2, rng);
        if self.max_new >= 3 && !self.enough(3) {
            // p = a * b with both one step away: the nearest partners of every b up to sqrt(x)
            let lo = near.lower(2);
            let end = near.lower((x as f64).sqrt() as u64 + 2);
            if lo < end {
                let expected = (end - lo) as f64 * 2.0 * len as f64 / 30.0;
                let within = (near.scale * (1 << rng.below(4)) as f64 * keep as f64 * x as f64 / expected).min(4e18) as u64;
                let mut j = near.lower(x / v[lo] + 1).min(len - 1);
                for &b in &v[lo..end] {
                    let q = x / b;
                    while j > 0 && v[j] > q {
                        j -= 1;
                    }
                    let a = v[j];
                    if a > 1 && a <= q && x - a * b < within {
                        list.push(Miss { r: x - a * b, p: a * b, a, b, cost: 3 });
                    }
                    if j + 1 < len && v[j + 1] <= limit / b {
                        let a = v[j + 1];
                        let r = (a * b).abs_diff(x);
                        if r < within {
                            list.push(Miss { r, p: a * b, a, b, cost: 3 });
                        }
                    }
                }
                if list.len() < keep {
                    near.scale = (near.scale * 1.1).min(1e6);
                } else if list.len() > 8 * keep {
                    near.scale *= 0.9;
                }
                self.finish_nearest(&mut list, keep, rng);
            }
        }
        if !self.enough(2) {
            self.divided(near, keep, rng);
        }
    }

    /// `x = y*k +- k'`, `y*k` or `y/k` with `y = p +- r` and `p` next to `y`.
    fn divided(&mut self, near: &Near, keep: usize, rng: &mut Rng) {
        let (x, limit) = (self.x, self.s.limit);
        let mut ys: Vec<(u64, u64)> = vec![];
        for d in self.kv {
            for z in [x.saturating_sub(d.v), if x <= limit - d.v { x + d.v } else { 0 }] {
                if z > 1 {
                    ys.extend(self.kv.iter().filter(|e| e.v > 1).filter_map(|e| Some((e.div(z)?, z))));
                }
            }
            if d.v > 1 {
                ys.extend(d.div(x).map(|y| (y, 0)));
                if x <= d.lim {
                    ys.push((x * d.v, 0));
                }
            }
        }
        let mut late: Vec<(u64, u64, u64, u64)> = vec![];
        for (y, z) in ys {
            if y < 2 || y == x || self.has(y) || 1 + (z != 0) as usize >= self.max_new {
                continue;
            }
            let j = near.lower(y);
            for &p in &near.v[j.saturating_sub(2)..(j + 2).min(near.v.len())] {
                if p != y && p != x {
                    late.push((p.abs_diff(y), p, y, z));
                }
            }
        }
        if late.len() > 4 * keep {
            late.select_nth_unstable(4 * keep);
            late.truncate(4 * keep);
        }
        late.sort_unstable();
        for (i, (r, p, y, z)) in late.into_iter().enumerate() {
            let known = self.has(p);
            if !known && !self.one_step(p) {
                continue;
            }
            let mut plan = vec![];
            if !known {
                plan.push(p);
            }
            if !self.has(r) {
                if !self.one_step(r) {
                    if i >= keep || 1 + (z != 0) as usize + !known as usize + 2 > self.max_new {
                        continue;
                    }
                    let Some(w) = self.two_steps(r, rng) else { continue };
                    plan.push(w);
                }
                plan.push(r);
            }
            plan.push(y);
            if z != 0 {
                plan.push(z);
            }
            self.offer(&plan, rng);
        }
    }
}

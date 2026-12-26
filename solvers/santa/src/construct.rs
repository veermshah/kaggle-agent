//! A first valid value set, from nothing but the puzzle.
//!
//! Targets are built one after another. Each uses the shortest plan the rebuild search finds over what is already
//! there; when it finds none, the target is split as `x = q*b +- r` with `b` near the set, choosing the split whose
//! parts look cheapest, and the parts are built first.

use crate::anneal::Anneal;
use crate::puzzle::{Instr, Program, Puzzle};
use crate::rebuild::{Finder, Near, Plan, MAX_PLAN};
use crate::rng::Rng;
use crate::state::{NONE, SLOTS};

struct Builder<'a> {
    a: Anneal<'a>,
    near: Near,
    grown: usize,
}

impl Builder<'_> {
    fn add(&mut self, v: u64) {
        if self.a.s.look(v) == NONE {
            self.a.s.enumerate(v);
            self.a.s.add(v);
            self.a.s.sync_pairs();
            self.grown += 1;
        }
    }

    fn plan(&mut self, x: u64) -> Option<Plan> {
        let s = &self.a.s;
        if self.near.v.is_empty() || self.grown > 3 {
            self.near.fill(s);
            self.grown = 0;
        }
        let mut inside = vec![false; SLOTS + 1];
        s.al.iter().for_each(|&y| inside[y as usize] = true);
        let mut f = Finder::new(s, &s.av, &inside, x, 0, MAX_PLAN - 1);
        f.short_plans(&self.near, &mut self.a.rng);
        if f.best.is_none_or(|b| b.n > 2) {
            f.near_plans(&mut self.near, 100, &mut self.a.rng);
        }
        f.best
    }

    fn build(&mut self, x: u64) {
        if self.a.s.look(x) != NONE {
            return;
        }
        if x == 1 || self.a.s.pairs.has(x) {
            self.add(x);
            return;
        }
        if let Some(p) = self.plan(x) {
            p.v[..p.n].iter().for_each(|&v| self.add(v));
            self.add(x);
            return;
        }
        let (b, q, minus) = self.split(x).unwrap_or_else(|| {
            // x is smaller than everything there is
            self.add(1);
            self.add(2);
            (2, x / 2, false)
        });
        self.build(b);
        self.build(q);
        let m = q * b;
        self.add(m);
        if m != x {
            self.build(if minus { m - x } else { x - m });
            self.add(x);
        }
    }

    /// The target that is cheapest to add now.
    fn next(&mut self, left: &[u64]) -> usize {
        let mut best = (f64::MAX, 0);
        for (i, &t) in left.iter().enumerate() {
            let c = if self.a.s.look(t) != NONE {
                -1.0
            } else if self.a.s.pairs.has(t) {
                0.0
            } else {
                self.plan(t).map_or(20.0 + (t as f64).log2(), |p| p.n as f64)
            };
            let c = c + self.a.rng.unit() * 0.9;
            if c < best.0 {
                best = (c, i);
            }
        }
        best.1
    }

    fn guess(&self, v: u64) -> f64 {
        if v == 0 || self.a.s.look(v) != NONE {
            0.0
        } else if self.a.s.pairs.has(v) {
            1.0
        } else {
            1.5 + (64 - v.leading_zeros()) as f64 / 9.0
        }
    }
    /// `x = q*b + r`, or `q*b - r` if the last field is true.
    fn split(&mut self, x: u64) -> Option<(u64, u64, bool)> {
        let mut best = (f64::MAX, None);
        let step = (self.near.v.len() / 20_000).max(1);
        let mut rng = Rng::new(self.a.rng.next());
        let mut noise = || rng.unit();
        let skip = self.a.rng.below(step);
        let far = self.near.v.iter().skip(skip).step_by(step).map(|&b| (b, 1.0));
        for (b, extra) in self.a.s.av.iter().map(|d| (d.v, 0.0)).chain(far) {
            if b < 2 || b > x {
                continue;
            }
            let (q, r) = (x / b, x % b);
            for (q, r, minus) in [(q, r, false), (q + 1, b - r, true)] {
                if q > self.a.s.limit / b || q >= x {
                    continue;
                }
                let c = extra + self.guess(q) + self.guess(r) + (r > 0) as u8 as f64 + (q > 1) as u8 as f64 + noise() * 0.5;
                if c < best.0 {
                    best = (c, Some((b, q, minus)));
                }
            }
        }
        best.1
    }
}

/// Adds the targets one at a time, the cheapest first, and stirs the set in between for `seconds` in all: a small set
/// is easy to keep good, and what it consists of is what later targets are built from.
pub fn construct(p: &Puzzle, seconds: f64, spares: f64, rng: &mut Rng) -> Vec<u64> {
    let mut b = Builder { a: Anneal::new(p, &[], rng.next()), near: Near::default(), grown: 0 };
    b.a.s.sync_pairs();
    if p.starts.iter().all(|&v| v == 1) {
        b.add(2);
    }
    let mut left = p.targets.clone();
    let n = left.len() as f64;
    while !left.is_empty() {
        let i = b.next(&left);
        let t = left.swap_remove(i);
        b.build(t);
        let k = n - left.len() as f64;
        if seconds > 0.0 {
            b.a.stir(seconds * 2.0 * k / (n * (n + 1.0)), spares);
            b.near.v.clear();
            b.a.s.sync_pairs();
        }
    }
    b.a.s.prune(rng);
    b.a.s.values()
}

/// A long but always valid program: every target alone, bit by bit, with two registers besides the starting values.
pub fn plain(p: &Puzzle) -> Program {
    let (one, acc) = (p.starts.len() as u8, p.starts.len() as u8 + 1);
    let mut prog = vec![Instr { op: b'/', a: 0, b: 0, d: one }];
    for &t in p.targets.iter().filter(|t| **t > 1 && !p.starts.contains(t)) {
        let top = 63 - t.leading_zeros();
        for k in (0..top).rev() {
            let from = if k + 1 == top { one } else { acc };
            prog.push(Instr { op: b'+', a: from, b: from, d: acc });
            if t >> k & 1 == 1 {
                prog.push(Instr { op: b'+', a: acc, b: one, d: acc });
            }
        }
    }
    prog
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::replay;

    #[test]
    fn plain_is_valid() {
        let p = Puzzle { id: "t".into(), starts: vec![3, 5], targets: vec![1, 2, 3, 1023, (1 << 59) + 12345], limit: 1 << 60, registers: 48 };
        replay(&p, &plain(&p)).unwrap();
    }
}

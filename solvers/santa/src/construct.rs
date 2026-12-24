//! A first valid value set, from nothing but the puzzle.
//!
//! Targets are built one after another. Each uses the shortest plan the rebuild search finds over what is already
//! there; when it finds none, the target is split as `x = q*b +- r` with `b` near the set, choosing the split whose
//! parts look cheapest, and the parts are built first.

use crate::puzzle::{Instr, Program, Puzzle};
use crate::rebuild::{Finder, Near, MAX_PLAN};
use crate::rng::Rng;
use crate::state::{State, NONE, SLOTS};

struct Builder<'a> {
    s: State<'a>,
    near: Near,
    grown: usize,
}

impl Builder<'_> {
    fn add(&mut self, v: u64) {
        if self.s.look(v) == NONE {
            self.s.enumerate(v);
            self.s.add(v);
            self.s.sync_pairs();
            self.grown += 1;
        }
    }

    fn build(&mut self, x: u64, rng: &mut Rng) {
        if self.s.look(x) != NONE {
            return;
        }
        if x == 1 || self.s.pairs.has(x) {
            self.add(x);
            return;
        }
        if self.near.v.is_empty() || self.grown > 3 {
            self.near.fill(&self.s);
            self.grown = 0;
        }
        let mut inside = vec![false; SLOTS + 1];
        self.s.al.iter().for_each(|&y| inside[y as usize] = true);
        let mut f = Finder::new(&self.s, &self.s.av, &inside, x, 0, MAX_PLAN - 1);
        f.short_plans(&self.near, rng);
        if f.best.is_none_or(|b| b.n > 2) {
            f.near_plans(&mut self.near, 100, rng);
        }
        if let Some(p) = f.best {
            p.v[..p.n].iter().for_each(|&v| self.add(v));
            self.add(x);
            return;
        }
        let (b, q, minus) = self.split(x, rng).unwrap_or_else(|| {
            // x is smaller than everything there is
            self.add(1);
            self.add(2);
            (2, x / 2, false)
        });
        self.build(b, rng);
        self.build(q, rng);
        let m = q * b;
        self.add(m);
        if m != x {
            self.build(if minus { m - x } else { x - m }, rng);
            self.add(x);
        }
    }

    fn guess(&self, v: u64) -> f64 {
        if v == 0 || self.s.look(v) != NONE {
            0.0
        } else if self.s.pairs.has(v) {
            1.0
        } else {
            1.5 + (64 - v.leading_zeros()) as f64 / 9.0
        }
    }
    /// `x = q*b + r`, or `q*b - r` if the last field is true.
    fn split(&self, x: u64, rng: &mut Rng) -> Option<(u64, u64, bool)> {
        let mut best = (f64::MAX, None);
        let step = (self.near.v.len() / 20_000).max(1);
        let far = self.near.v.iter().skip(rng.below(step)).step_by(step).map(|&b| (b, 1.0));
        for (b, extra) in self.s.av.iter().map(|d| (d.v, 0.0)).chain(far) {
            if b < 2 || b > x {
                continue;
            }
            let (q, r) = (x / b, x % b);
            for (q, r, minus) in [(q, r, false), (q + 1, b - r, true)] {
                if q > self.s.limit / b || q >= x {
                    continue;
                }
                let c = extra + self.guess(q) + self.guess(r) + (r > 0) as u8 as f64 + (q > 1) as u8 as f64 + rng.unit() * 0.5;
                if c < best.0 {
                    best = (c, Some((b, q, minus)));
                }
            }
        }
        best.1
    }
}

pub fn construct(p: &Puzzle, rng: &mut Rng) -> Vec<u64> {
    let mut b = Builder { s: State::new(p, &[]), near: Near::default(), grown: 0 };
    b.s.sync_pairs();
    if p.starts.iter().all(|&v| v == 1) {
        b.add(2);
    }
    let mut order = p.targets.clone();
    order.sort_by_cached_key(|&t| ((t as f64).ln() * 100.0 + rng.unit() * 60.0) as u64);
    for &t in &order {
        b.build(t, rng);
    }
    b.s.prune(rng);
    b.s.values()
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

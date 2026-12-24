//! Slow cooling over value sets with a variable number of spare values.
//!
//! Values that are not needed are spares. A spare is added at rate `s` (any value with at least two relations to the
//! set) and every value that could go is dropped at rate 1, so the set keeps about `s` spares and drifts along
//! algebraic identities; letting `s` fall slowly squeezes the spares out. Between these cheap events, rebuild moves
//! replace a value's private cone by a numerically accidental construction (see `rebuild`). The scheme and its
//! schedule follow fleongg's published slow cooling engine (Apache-2.0); the code is independent.

use crate::puzzle::{Program, Puzzle};
use crate::rebuild::{Finder, Near, Plan};
use crate::rng::Rng;
use crate::schedule::schedule;
use crate::state::{Dv, State, NONE};
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct Params {
    pub seconds: f64,
    /// Spare values at the start and at the end.
    pub hot: f64,
    pub cold: f64,
    /// Share of the time for rebuild moves, and for pruned copies that may already be the best program.
    pub rebuild: f64,
    pub shrink: f64,
    /// Near misses completed per rebuild.
    pub keep: usize,
    pub trace: bool,
}

impl Default for Params {
    fn default() -> Self {
        Params { seconds: 10.0, hot: 1.0, cold: 0.01, rebuild: 0.5, shrink: 0.03, keep: 200, trace: false }
    }
}

#[derive(Default, Clone, Debug)]
pub struct Stats {
    pub adds: u64,
    /// Adds that were seen to change nothing before they were carried out.
    pub idle: u64,
    pub drops: u64,
    pub rebuilds: u64,
    pub searched: u64,
    pub near: u64,
    pub accepted: [u64; 2],
    pub gained: [i64; 2],
    pub unplaced: u64,
}

pub struct Anneal<'a> {
    pub s: State<'a>,
    pub rng: Rng,
    /// Shortest program so far and its value set.
    pub best: Option<(Program, Vec<u64>)>,
    /// Smaller sets for which no order with few enough registers was found yet, smallest first.
    pub unplaced: Vec<Vec<u64>>,
    near: Near,
    cone: Vec<u32>,
    inside: Vec<bool>,
    kv: Vec<Dv>,
    pub stats: Stats,
    /// How often a drop chooses the worse connected of two spares.
    pub choosy: f64,
}

impl<'a> Anneal<'a> {
    pub fn new(p: &'a Puzzle, values: &[u64], seed: u64) -> Self {
        let s = State::new(p, values);
        Anneal { s, rng: Rng::new(seed), best: None, unplaced: vec![], near: Near::default(), cone: vec![], inside: vec![], kv: vec![], stats: Stats::default(), choosy: 0.5 }
    }
    pub fn best_len(&self) -> usize {
        self.best.as_ref().map_or(usize::MAX, |b| b.0.len())
    }

    /// Prunes a copy of the present set and keeps it if it makes a shorter program.
    fn shrink(&mut self, tries: usize, iters: usize) {
        let mut c = State::new(self.s.p, &self.s.values());
        c.prune(&mut self.rng);
        self.place(&c, tries, iters);
    }
    fn place(&mut self, c: &State, tries: usize, iters: usize) {
        if c.cost() >= self.best_len() {
            return;
        }
        if let Some(prog) = schedule(c, tries, iters, &mut self.rng) {
            self.best = Some((prog, c.values()));
            let n = self.best_len();
            self.unplaced.retain(|u| u.len() < n);
            return;
        }
        self.stats.unplaced += 1;
        let v = c.values();
        let at = self.unplaced.partition_point(|u| u.len() < v.len());
        self.unplaced.insert(at, v);
        self.unplaced.truncate(6);
    }
    /// Tries hard to order the sets that did not fit the registers.
    pub fn place_leftovers(&mut self, seconds: f64) {
        let t = Instant::now();
        let mut round = 0;
        while !self.unplaced.is_empty() && t.elapsed().as_secs_f64() < seconds {
            let i = round % self.unplaced.len();
            round += 1;
            let c = State::new(self.s.p, &self.unplaced[i]);
            if let Some(prog) = schedule(&c, 1, 40_000, &mut self.rng) {
                self.best = Some((prog, c.values()));
                self.unplaced.truncate(i);
            }
        }
    }

    // ---- events

    fn event(&mut self, spares: f64) {
        let n = self.s.spares();
        if self.rng.unit() * (spares + n as f64) >= spares {
            let mut x = self.s.pick_spare(n, &mut self.rng);
            if n > 1 && self.rng.unit() < self.choosy {
                let y = self.s.pick_spare(n, &mut self.rng);
                if self.s.inc[y as usize].len() < self.s.inc[x as usize].len() {
                    x = y;
                }
            }
            self.s.remove(x);
            self.stats.drops += 1;
            return;
        }
        self.s.sync_pairs();
        let cand = &self.s.pairs.cand;
        if cand.is_empty() || !self.s.has_room() {
            return;
        }
        let w = cand[self.rng.below(cand.len())];
        if self.s.look(w) != NONE {
            return;
        }
        self.s.enumerate(w);
        if self.s.rel.len() >= 2 && self.s.rel_derives(w) {
            self.stats.adds += 1;
            if !self.s.would_free(w) {
                // Nothing comes of `w` if it is dropped before anything else happens.
                let next = self.rng.unit() * (spares + n as f64 + 1.0) - spares;
                if (0.0..1.0).contains(&next) {
                    self.stats.idle += 1;
                    return;
                }
            }
            self.s.add(w);
        }
    }

    fn rebuild_move(&mut self, spares: f64, keep: usize) {
        self.stats.rebuilds += 1;
        self.s.sync_pairs();
        self.s.pick_supports(&mut self.rng);
        let x = self.s.al[self.rng.below(self.s.al.len())];
        if self.s.is_free(x) {
            return;
        }
        let up = self.rng.unit() < (spares / self.s.pairs.cand.len().max(50) as f64).min(0.5);
        let mut cone = std::mem::take(&mut self.cone);
        self.s.private_cone(x, 9, &mut self.rng, &mut cone);
        if cone.len() + up as usize >= 2 && !cone.is_empty() {
            if let Some(p) = self.find(x, cone.len(), up, keep) {
                self.s.release_cone(&cone);
                self.apply(&p, &cone, up);
            } else {
                self.s.release_cone(&cone);
            }
        } else {
            self.s.release_cone(&cone);
        }
        self.cone = cone;
    }
    fn find(&mut self, x: u32, cone: usize, up: bool, keep: usize) -> Option<Plan> {
        self.stats.searched += 1;
        self.s.closure_without_cone(&mut self.inside);
        self.kv.clear();
        self.kv.extend(self.s.al.iter().zip(&self.s.av).filter(|(&y, _)| self.inside[y as usize]).map(|(_, d)| *d));
        if self.near.v.is_empty() || self.near.age >= 16 {
            self.s.pairs.refresh();
            self.near.fill(&self.s);
        }
        self.near.age += 1;
        let mut f = Finder::new(&self.s, &self.kv, &self.inside, self.s.val[x as usize], cone, cone + up as usize);
        f.short_plans(&self.near, &mut self.rng);
        if cone >= 3 && f.best.is_none_or(|b| b.net > -1) {
            self.stats.near += 1;
            f.near_plans(&mut self.near, keep, &mut self.rng);
        }
        f.best.filter(|b| b.net <= up as i32)
    }
    fn apply(&mut self, plan: &Plan, cone: &[u32], up: bool) {
        let before = self.s.cost();
        let mut added = vec![];
        for &w in &plan.v[..plan.n] {
            if self.s.look(w) != NONE {
                continue;
            }
            self.s.enumerate(w);
            if !self.s.rel_derives(w) {
                continue;
            }
            added.push(self.s.add(w));
        }
        for &r in cone {
            if !added.contains(&r) && self.s.can_drop(r) {
                self.s.remove(r);
            }
        }
        if self.s.cost() > before + up as usize {
            for &a in added.iter().rev() {
                if self.s.can_drop(a) {
                    self.s.remove(a);
                }
            }
            return;
        }
        self.stats.accepted[plan.near as usize] += 1;
        self.stats.gained[plan.near as usize] += before as i64 - self.s.cost() as i64;
    }

    // ---- schedule

    /// Events and rebuild moves, half of the time each, at a fixed number of spares.
    pub fn stir(&mut self, seconds: f64, spares: f64) {
        let t0 = Instant::now();
        let mut rebuild_time = 0.0;
        self.near.v.clear();
        loop {
            let t = t0.elapsed().as_secs_f64();
            if t >= seconds {
                return;
            }
            if rebuild_time < 0.5 * t {
                self.rebuild_move(spares, 200);
                rebuild_time += t0.elapsed().as_secs_f64() - t;
            } else {
                (0..32).for_each(|_| self.event(spares));
            }
        }
    }

    /// One cooling from the present set, of which `done` seconds have already passed (after a restart). The result is
    /// in `best`, if some set fits the registers. `tick` is called every half minute with the seconds done, to save
    /// the state; it returns false to break off, and then so does this.
    pub fn cool(&mut self, q: &Params, done: f64, tick: &mut dyn FnMut(&Self, f64) -> bool) -> bool {
        let t0 = Instant::now();
        let (mut rebuild_time, mut shrink_time, mut traced, mut ticked) = (0.0, 0.0, -1i64, 0.0);
        loop {
            let t = t0.elapsed().as_secs_f64();
            if done + t >= q.seconds {
                break;
            }
            if t - ticked >= 30.0 {
                ticked = t;
                if !tick(self, done + t) {
                    return false;
                }
            }
            let f = (done + t) / q.seconds;
            let spares = q.hot * (q.cold / q.hot).powf(f);
            if q.trace && (f * 20.0) as i64 != traced {
                traced = (f * 20.0) as i64;
                eprintln!("  t {t:7.1} s {spares:.3} size {} best {} cand {} S1 {} {:?}", self.s.cost(), self.best_len(), self.s.pairs.cand.len(), self.s.pairs.used, self.stats);
            }
            if shrink_time < q.shrink * t {
                self.shrink(1, 3000);
                shrink_time += t0.elapsed().as_secs_f64() - t;
            } else if rebuild_time < q.rebuild * t {
                self.rebuild_move(spares, q.keep);
                rebuild_time += t0.elapsed().as_secs_f64() - t;
            } else {
                for _ in 0..32 {
                    self.event(spares);
                }
            }
        }
        self.shrink(4, 20_000);
        self.place_leftovers(0.05 * q.seconds + 1.0);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::construct::construct;
    use crate::verify::replay;

    fn puzzle() -> Puzzle {
        Puzzle { id: "t".into(), starts: vec![7, 18, 19], targets: vec![45_440, 121_766, 121_851, 327_180, 5_562_128, 22_902_880], limit: 51_715_707, registers: 48 }
    }

    #[test]
    fn bookkeeping_survives_random_moves() {
        let p = puzzle();
        let v = construct(&p, 0.0, 0.0, &mut Rng::new(1));
        for seed in 0..4 {
            random_moves(&p, &v, seed);
        }
    }
    fn random_moves(p: &Puzzle, v: &[u64], seed: u64) {
        let mut a = Anneal::new(p, v, seed);
        a.s.check().unwrap();
        for i in 0..20_000 {
            let spares = [3.0, 0.3][i / 2000 % 2];
            if i % 10 == 0 {
                a.rebuild_move(spares * 50.0, 20);
            } else {
                a.event(spares);
            }
            if i % 20 == 0 {
                let w = a.s.pairs.cand[a.rng.below(a.s.pairs.cand.len().max(1))];
                a.s.spares();
                if a.s.look(w) == NONE && w != 1 {
                    a.s.enumerate(w);
                    if a.s.rel_derives(w) {
                        let told = a.s.would_free(w);
                        let before: Vec<bool> = (0..512).map(|u| a.s.can_drop(u)).collect();
                        let x = a.s.add(w);
                        let more = (0..512).any(|u| u != x && a.s.can_drop(u) && !before[u as usize]);
                        assert_eq!(told, more, "step {i}");
                        a.s.remove(x);
                    }
                }
            }
            if i % 100 < 2 {
                a.s.check().unwrap_or_else(|e| panic!("step {i}: {e}"));
            }
        }
        assert!(a.stats.adds > 100 && a.stats.accepted.iter().all(|&n| n > 5), "{:?}", a.stats);
    }

    #[test]
    fn finds_a_short_valid_program() {
        let p = puzzle();
        let v = construct(&p, 0.0, 0.0, &mut Rng::new(1));
        let mut a = Anneal::new(&p, &v, 3);
        assert!(a.cool(&Params { seconds: 1.0, ..Default::default() }, 0.0, &mut |_, _| true));
        let (prog, _) = a.best.unwrap();
        replay(&p, &prog).unwrap();
        assert!(prog.len() <= 22, "{}", prog.len());
    }
}

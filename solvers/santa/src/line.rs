//! Second stage of the register allocation: annealing on the order itself.
//!
//! The state is a sequence of all values with one recipe each. Blocks of up to eight values are moved, or a value
//! switches to another recipe whose operands already come earlier. The demand for registers outside the changed
//! window depends only on which values are done, so a move costs time in proportion to its window.

use crate::puzzle::{Instr, Program};
use crate::rng::Rng;
use crate::state::NONE;

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Recipe {
    pub op: u8,
    pub a: u32,
    pub b: u32,
}

pub struct Line<'r> {
    starts: usize,
    registers: i32,
    /// All recipes of every node; nodes `0..starts` are the starting values.
    recipes: &'r [Vec<Recipe>],
    cur: Vec<Recipe>,
    order: Vec<u32>,
    pos: Vec<i32>,
    users: Vec<Vec<u32>>,
    /// The user that comes last, `NONE` for a value nobody uses.
    last: Vec<u32>,
    /// Registers in use at each step.
    need: Vec<i32>,
    used_starts: i32,
    saved_last: Vec<(u32, u32)>,
    saved_need: Vec<i32>,
}

impl<'r> Line<'r> {
    pub fn new(starts: usize, registers: usize, recipes: &'r [Vec<Recipe>], cur: Vec<Recipe>, order: Vec<u32>) -> Self {
        let n = cur.len();
        let mut l = Line {
            starts,
            registers: registers as i32,
            recipes,
            cur,
            pos: vec![-1; n],
            users: vec![vec![]; n],
            last: vec![NONE; n],
            need: vec![0; order.len()],
            order,
            used_starts: 0,
            saved_last: vec![],
            saved_need: vec![],
        };
        for (t, &x) in l.order.iter().enumerate() {
            l.pos[x as usize] = t as i32;
        }
        for i in starts..n {
            let r = l.cur[i];
            l.join(i as u32, r);
        }
        for v in 0..n {
            l.last[v] = l.latest(v as u32);
        }
        l.used_starts = (0..starts).filter(|&v| l.last[v] != NONE).count() as i32;
        l.demand(0, l.order.len());
        l
    }

    fn join(&mut self, x: u32, r: Recipe) {
        self.users[r.a as usize].push(x);
        if r.b != r.a {
            self.users[r.b as usize].push(x);
        }
    }
    fn leave(&mut self, x: u32, r: Recipe) {
        self.users[r.a as usize].retain(|&u| u != x);
        self.users[r.b as usize].retain(|&u| u != x);
    }
    fn latest(&self, v: u32) -> u32 {
        self.users[v as usize].iter().copied().max_by_key(|&u| self.pos[u as usize]).unwrap_or(NONE)
    }
    fn update_last(&mut self, v: u32) {
        let l = self.latest(v);
        if l != self.last[v as usize] {
            self.saved_last.push((v, self.last[v as usize]));
            self.last[v as usize] = l;
        }
    }

    /// Fills `need[from..to]`.
    fn demand(&mut self, from: usize, to: usize) {
        let mut n = if from == 0 { self.used_starts } else { self.need[from - 1] - (self.last[self.order[from - 1] as usize] == NONE) as i32 };
        for t in from..to {
            let x = self.order[t];
            let r = self.cur[x as usize];
            n += 1 - (self.last[r.a as usize] == x) as i32 - (r.b != r.a && self.last[r.b as usize] == x) as i32;
            self.need[t] = n;
            n -= (self.last[x as usize] == NONE) as i32;
        }
    }
    /// Overflow, and a little for every register in use, which gives flat stretches a slope.
    fn cost(&self, from: usize, to: usize, slope: f64) -> f64 {
        let (mut over, mut sum) = (0, 0);
        for &n in &self.need[from..to] {
            over += (n - self.registers).max(0);
            sum += n;
        }
        over as f64 + slope * sum as f64
    }
    pub fn overflow(&self) -> i32 {
        self.need.iter().map(|&n| (n - self.registers).max(0)).sum()
    }

    fn rotate(&mut self, from: usize, mid: usize, to: usize) {
        self.order[from..to].rotate_left(mid - from);
        for t in from..to {
            self.pos[self.order[t] as usize] = t as i32;
        }
    }

    fn undo_window(&mut self, from: usize) {
        while let Some((v, l)) = self.saved_last.pop() {
            self.last[v as usize] = l;
        }
        self.used_starts = (0..self.starts).filter(|&v| self.last[v] != NONE).count() as i32;
        let n = self.saved_need.len();
        self.need[from..from + n].copy_from_slice(&self.saved_need);
    }

    /// Recomputes `need` in the window; keeps the change if the Metropolis rule likes it.
    fn judge(&mut self, from: usize, to: usize, temp: f64, slope: f64, rng: &mut Rng) -> bool {
        let old = self.cost(from, to, slope);
        self.saved_need.clear();
        self.saved_need.extend_from_slice(&self.need[from..to]);
        self.demand(from, to);
        let d = self.cost(from, to, slope) - old;
        d <= 0.0 || rng.unit() < (-d / temp).exp()
    }

    fn move_block(&mut self, temp: f64, slope: f64, rng: &mut Rng) {
        let n = self.order.len();
        let len = 1 + rng.below(8).min(rng.below(8));
        if n <= len {
            return;
        }
        let i = rng.below(n - len + 1);
        let most = [4, 16, 64][rng.below(3)];
        let reach = 1 + rng.below(most);
        let inside = |p: i32, a: usize, b: usize| p >= a as i32 && p < b as i32;
        // How far can the block order[i..i + len] go?
        let (from, mid, to) = if rng.below(2) == 0 {
            let mut e = i + len;
            while e < n && e < i + len + reach {
                let r = self.cur[self.order[e] as usize];
                if inside(self.pos[r.a as usize], i, i + len) || inside(self.pos[r.b as usize], i, i + len) {
                    break;
                }
                e += 1;
            }
            (i, i + len, e)
        } else {
            let mut low = i.saturating_sub(reach) as i32;
            for t in i..i + len {
                let r = self.cur[self.order[t] as usize];
                for p in [self.pos[r.a as usize], self.pos[r.b as usize]] {
                    if p < i as i32 {
                        low = low.max(p + 1);
                    }
                }
            }
            (low as usize, i, i + len)
        };
        if from == mid || mid == to {
            return;
        }
        self.saved_last.clear();
        self.rotate(from, mid, to);
        let back = to - (mid - from);
        let block = if from == i { back..to } else { from..from + len };
        for t in block {
            let r = self.cur[self.order[t] as usize];
            self.update_last(r.a);
            self.update_last(r.b);
        }
        if !self.judge(from, to, temp, slope, rng) {
            self.rotate(from, back, to);
            self.undo_window(from);
        }
    }

    fn switch(&mut self, temp: f64, slope: f64, rng: &mut Rng) {
        let t = rng.below(self.order.len());
        let x = self.order[t];
        let all = &self.recipes[x as usize];
        if all.len() < 2 {
            return;
        }
        let new = all[rng.below(all.len())];
        let old = self.cur[x as usize];
        if new == old || self.pos[new.a as usize] >= t as i32 || self.pos[new.b as usize] >= t as i32 {
            return;
        }
        self.saved_last.clear();
        // The window starts where the first of the four operands was or will be used last.
        let mut from = t as i32;
        let ends = |l: &Self, v: u32| if l.last[v as usize] == NONE { l.pos[v as usize] } else { l.pos[l.last[v as usize] as usize] };
        for v in [old.a, old.b, new.a, new.b] {
            from = from.min(ends(self, v));
        }
        self.leave(x, old);
        self.join(x, new);
        self.cur[x as usize] = new;
        for v in [old.a, old.b, new.a, new.b] {
            self.update_last(v);
            from = from.min(ends(self, v));
        }
        self.used_starts = (0..self.starts).filter(|&v| self.last[v] != NONE).count() as i32;
        let from = from.max(0) as usize;
        if !self.judge(from, t + 1, temp, slope, rng) {
            self.leave(x, new);
            self.join(x, old);
            self.cur[x as usize] = old;
            self.undo_window(from);
        }
    }

    /// Anneals until the order fits the registers or `moves` run out.
    pub fn fit(&mut self, moves: usize, hot: f64, slope: f64, rng: &mut Rng) -> bool {
        for k in 0..moves {
            if k % 64 == 0 && self.overflow() == 0 {
                return true;
            }
            let temp = hot * (0.05f64).powf(k as f64 / moves as f64);
            if rng.below(4) == 0 {
                self.switch(temp, slope, rng);
            } else {
                self.move_block(temp, slope, rng);
            }
        }
        self.overflow() == 0
    }

    /// The program; `None` if the order needs too many registers.
    pub fn program(&self) -> Option<Program> {
        let mut reg = vec![usize::MAX; self.cur.len()];
        let mut free: Vec<usize> = (0..self.registers as usize).rev().collect();
        for i in 0..self.starts {
            reg[i] = i;
            if self.last[i] != NONE {
                free.retain(|&r| r != i);
            }
        }
        let mut prog = vec![];
        for &x in &self.order {
            let r = self.cur[x as usize];
            let (ra, rb) = (reg[r.a as usize], reg[r.b as usize]);
            if self.last[r.a as usize] == x {
                free.push(ra);
            }
            if r.b != r.a && self.last[r.b as usize] == x {
                free.push(rb);
            }
            let d = *free.last()?;
            prog.push(Instr { op: r.op, a: ra as u8, b: rb as u8, d: d as u8 });
            reg[x as usize] = d;
            if self.last[x as usize] != NONE {
                free.pop();
            }
        }
        Some(prog)
    }

    #[cfg(test)]
    pub fn check(&self) {
        let mut fresh = Line::new(self.starts, self.registers as usize, self.recipes, self.cur.clone(), self.order.clone());
        assert_eq!(self.need, fresh.need);
        assert_eq!(self.last, fresh.last);
        fresh.demand(0, self.order.len());
        for (t, &x) in self.order.iter().enumerate() {
            let r = self.cur[x as usize];
            assert!(self.pos[r.a as usize] < t as i32 && self.pos[r.b as usize] < t as i32);
        }
    }
}

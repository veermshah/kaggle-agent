//! Turning a value set into a program: an order, one recipe per value, and 48 registers.
//!
//! The order is lazy. Targets are requested one after another and a value is computed only when something needs it,
//! except when computing it frees an operand's register right away. That leaves few choices (the order of the
//! requests, which operand is prepared first, which recipe is used) and simulated annealing over them minimises the
//! register overflow. Lazy ordering is described in Viktor Barbarich's public notebook; the code here is new.

use crate::puzzle::{Instr, Program};
use crate::rng::Rng;
use crate::state::{State, NONE, SLOTS};

#[derive(Clone, Copy)]
struct Recipe {
    op: u8,
    a: u32,
    b: u32,
}

pub struct Scheduler {
    n: usize,
    starts: usize,
    registers: usize,
    recipes: Vec<Vec<Recipe>>,
    pick: Vec<u32>,
    flip: Vec<bool>,
    request: Vec<u32>,
    // scratch
    users: Vec<Vec<u32>>,
    left: Vec<u32>,
    done: Vec<bool>,
    stack: Vec<u32>,
    pub order: Vec<u32>,
    live: usize,
    overflow: usize,
    pub peak: usize,
}

impl Scheduler {
    /// Nodes `0..starts` are the starting values in register order; `None` when the set is not closed.
    pub fn new(s: &State, rng: &mut Rng) -> Option<Scheduler> {
        // A random closure order gives every value a rank; recipes may only use values of lower rank.
        let slots = s.val.len();
        let mut rank = vec![NONE; slots];
        let mut nodes: Vec<u32> = vec![];
        for &v in &s.p.starts {
            let x = s.look(v);
            if rank[x as usize] == NONE {
                rank[x as usize] = nodes.len() as u32;
            }
            nodes.push(x);
        }
        let starts = nodes.len();
        let mut front: Vec<u32> = s.starts.clone();
        let mut queued = vec![false; slots];
        front.iter().for_each(|&x| queued[x as usize] = true);
        if s.one != NONE && !queued[s.one as usize] {
            queued[s.one as usize] = true;
            front.push(s.one);
        }
        while !front.is_empty() {
            let i = rng.below(front.len());
            let v = front.swap_remove(i);
            if rank[v as usize] == NONE {
                rank[v as usize] = nodes.len() as u32;
                nodes.push(v);
            }
            for l in &s.inc[v as usize] {
                for y in [l.p, l.q, l.gives].map(|y| y as u32) {
                    if y < SLOTS as u32 && !queued[y as usize] && s.recipes(y).any(|(_, a, b)| rank[a as usize] != NONE && rank[b as usize] != NONE) {
                        queued[y as usize] = true;
                        front.push(y);
                    }
                }
            }
        }
        if nodes.len() - starts != s.cost() {
            return None;
        }
        let n = nodes.len();
        let mut recipes = vec![vec![]; n];
        for i in starts..n {
            let x = nodes[i];
            if s.val[x as usize] == 1 {
                recipes[i].push(Recipe { op: b'/', a: 0, b: 0 });
            }
            for (op, a, b) in s.recipes(x) {
                let (ra, rb) = (rank[a as usize], rank[b as usize]);
                if ra < i as u32 && rb < i as u32 {
                    recipes[i].push(Recipe { op, a: ra, b: rb });
                }
            }
        }
        let pick = recipes.iter().map(|r| if r.is_empty() { 0 } else { rng.below(r.len()) as u32 }).collect();
        let flip = (0..n).map(|_| rng.below(2) == 0).collect();
        let request = (starts as u32..n as u32).collect();
        Some(Scheduler {
            n,
            starts,
            registers: s.p.registers,
            recipes,
            pick,
            flip,
            request,
            users: vec![vec![]; n],
            left: vec![0; n],
            done: vec![false; n],
            stack: vec![],
            order: Vec::with_capacity(n),
            live: 0,
            overflow: 0,
            peak: 0,
        })
    }

    #[inline]
    fn recipe(&self, x: usize) -> Recipe {
        self.recipes[x][self.pick[x] as usize]
    }

    fn emit(&mut self, x: u32) {
        let mut todo = vec![x];
        while let Some(x) = todo.pop() {
            let i = x as usize;
            if self.done[i] {
                continue;
            }
            self.done[i] = true;
            self.order.push(x);
            let r = self.recipe(i);
            for (k, o) in [r.a, r.b].into_iter().enumerate() {
                if k == 1 && r.a == r.b {
                    break;
                }
                self.left[o as usize] -= 1;
                if self.left[o as usize] == 0 {
                    self.live -= 1;
                }
            }
            let need = self.live + 1;
            self.peak = self.peak.max(need);
            self.overflow += need.saturating_sub(self.registers);
            if self.left[i] > 0 {
                self.live += 1;
            }
            // Anything that is ready and takes over the register of an operand costs nothing now.
            for (k, o) in [x, r.a, r.b].into_iter().enumerate() {
                if self.left[o as usize] == 1 || k == 0 {
                    for u in 0..self.users[o as usize].len() {
                        let c = self.users[o as usize][u];
                        if self.done[c as usize] {
                            continue;
                        }
                        let q = self.recipe(c as usize);
                        if self.done[q.a as usize] && self.done[q.b as usize] && (self.left[q.a as usize] == 1 || self.left[q.b as usize] == 1 || (self.left[c as usize] == 0 && self.live < self.registers)) {
                            todo.push(c);
                        }
                    }
                }
            }
        }
    }

    /// Runs the lazy order; returns the register overflow summed over the steps.
    fn evaluate(&mut self) -> usize {
        self.users.iter_mut().for_each(|u| u.clear());
        self.left.iter_mut().for_each(|x| *x = 0);
        self.done.iter_mut().for_each(|x| *x = false);
        self.order.clear();
        self.overflow = 0;
        self.peak = 0;
        for i in self.starts..self.n {
            let r = self.recipe(i);
            self.users[r.a as usize].push(i as u32);
            self.left[r.a as usize] += 1;
            if r.b != r.a {
                self.users[r.b as usize].push(i as u32);
                self.left[r.b as usize] += 1;
            }
        }
        self.live = 0;
        for i in 0..self.starts {
            self.done[i] = true;
            self.live += (self.left[i] > 0) as usize;
        }
        for q in 0..self.request.len() {
            self.stack.push(self.request[q]);
            while let Some(&x) = self.stack.last() {
                if self.done[x as usize] {
                    self.stack.pop();
                    continue;
                }
                let r = self.recipe(x as usize);
                let (f, g) = if self.flip[x as usize] { (r.a, r.b) } else { (r.b, r.a) };
                if !self.done[f as usize] {
                    self.stack.push(f);
                } else if !self.done[g as usize] {
                    self.stack.push(g);
                } else {
                    self.stack.pop();
                    self.emit(x);
                }
            }
        }
        self.overflow
    }

    /// Anneals until the order fits the registers or `iters` run out.
    pub fn fit(&mut self, iters: usize, rng: &mut Rng) -> bool {
        // Request in a random order first; roots (values nobody uses) are what matters, helpers follow.
        for i in (1..self.request.len()).rev() {
            let j = rng.below(i + 1);
            self.request.swap(i, j);
        }
        let users: Vec<bool> = {
            self.evaluate();
            (0..self.n).map(|i| !self.users[i].is_empty()).collect()
        };
        self.request.sort_by_key(|&x| users[x as usize]);
        let mut cur = self.evaluate();
        let roots = self.request.iter().take_while(|&&x| !users[x as usize]).count().max(2).min(self.request.len());
        for it in 0..iters {
            if cur == 0 {
                return true;
            }
            let temp = 3.0 * (1.0 - it as f64 / iters as f64) + 0.05;
            let kind = rng.below(8);
            let i;
            let mut j = 0;
            let mut old = 0;
            match kind {
                0..=2 => {
                    // move one request; sometimes pull a helper to the front part
                    i = if rng.below(6) == 0 { rng.below(self.request.len()) } else { rng.below(roots) };
                    j = rng.below(roots);
                    if i == j {
                        continue;
                    }
                    shift(&mut self.request, i, j);
                }
                3..=4 => {
                    i = self.starts + rng.below(self.n - self.starts);
                    self.flip[i] ^= true;
                }
                _ => {
                    i = self.starts + rng.below(self.n - self.starts);
                    if self.recipes[i].len() < 2 {
                        continue;
                    }
                    old = self.pick[i];
                    self.pick[i] = rng.below(self.recipes[i].len()) as u32;
                }
            }
            let c = self.evaluate();
            if c <= cur || rng.unit() < ((cur as f64 - c as f64) / temp).exp() {
                cur = c;
            } else {
                match kind {
                    0..=2 => shift(&mut self.request, j, i),
                    3..=4 => self.flip[i] ^= true,
                    _ => self.pick[i] = old,
                }
            }
        }
        cur == 0
    }

    /// The program of the last evaluated order; `None` if it needs too many registers.
    pub fn program(&mut self) -> Option<Program> {
        if self.evaluate() > 0 {
            return None;
        }
        let order = self.order.clone();
        let mut left = vec![0u32; self.n];
        for &x in &order {
            let r = self.recipe(x as usize);
            left[r.a as usize] += 1;
            if r.b != r.a {
                left[r.b as usize] += 1;
            }
        }
        let mut reg = vec![usize::MAX; self.n];
        let mut free: Vec<usize> = (0..self.registers).rev().collect();
        for i in 0..self.starts {
            reg[i] = i;
            if left[i] > 0 {
                free.retain(|&r| r != i);
            }
        }
        let mut prog = vec![];
        for &x in &order {
            let r = self.recipe(x as usize);
            let (a, b) = (r.a as usize, r.b as usize);
            let (ra, rb) = (reg[a], reg[b]);
            left[a] -= 1;
            if left[a] == 0 {
                free.push(ra);
            }
            if b != a {
                left[b] -= 1;
                if left[b] == 0 {
                    free.push(rb);
                }
            }
            let d = *free.last()?;
            prog.push(Instr { op: r.op, a: ra as u8, b: rb as u8, d: d as u8 });
            reg[x as usize] = d;
            if left[x as usize] > 0 {
                free.pop();
            }
        }
        Some(prog)
    }
}

fn shift(v: &mut [u32], from: usize, to: usize) {
    if from < to {
        v[from..=to].rotate_left(1);
    } else {
        v[to..=from].rotate_right(1);
    }
}

/// Tries a few random recipe rankings; `iters` annealing steps each.
pub fn schedule(s: &State, tries: usize, iters: usize, rng: &mut Rng) -> Option<Program> {
    for _ in 0..tries {
        let mut sc = Scheduler::new(s, rng)?;
        if sc.fit(iters, rng) {
            if let Some(p) = sc.program() {
                return Some(p);
            }
        }
    }
    None
}

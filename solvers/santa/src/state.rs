//! A program seen as the set of values it computes.
//!
//! Registers and order do not matter for the score, so the search works on the set V alone. `a+b=c` and `a*b=c`
//! inside V are *triples*: any two members give the third with one instruction, so V is a program exactly when every
//! value can be reached from the starting values through triples, and the program has |V \ starts| instructions.
//!
//! Walking over value sets held together by triples comes from goodpjw2008's public `triwalk`, and the bit matrix
//! that tells at once which values can be dropped from fleongg's slow cooling engine (both Apache-2.0); this is an
//! independent implementation.

use crate::pairs::{hash, PairTable};
use crate::puzzle::Puzzle;
use crate::rng::Rng;

pub const NONE: u32 = u32::MAX;
/// Most values a set can have, and the slot that stands for "nobody": never reachable.
pub const SLOTS: usize = 512;
const NOBODY: u16 = SLOTS as u16;

/// A value with what is needed to divide by it and to bound products without a division instruction.
#[derive(Clone, Copy)]
pub struct Dv {
    pub v: u64,
    pub hash: u64,
    pub lim: u64,
    inv: u64,
    maxq: u64,
    tz: u32,
}

impl Dv {
    pub fn new(v: u64, limit: u64) -> Self {
        let tz = v.trailing_zeros();
        let odd = v >> tz;
        let mut inv = odd; // Newton iteration for the inverse modulo 2^64
        for _ in 0..5 {
            inv = inv.wrapping_mul(2u64.wrapping_sub(odd.wrapping_mul(inv)));
        }
        Dv { v, hash: hash(v), lim: limit / v, inv, maxq: u64::MAX / v, tz }
    }
    /// `x / v` when exact.
    #[inline(always)]
    pub fn div(&self, x: u64) -> Option<u64> {
        let t = x.wrapping_mul(self.inv).rotate_right(self.tz);
        if t <= self.maxq {
            Some(t)
        } else {
            None
        }
    }
}

/// One bit per slot.
#[derive(Clone, Copy)]
#[repr(align(64))]
struct Row([u64; SLOTS / 64]);

impl Row {
    const EMPTY: Row = Row([0; SLOTS / 64]);
    const FULL: Row = Row([!0; SLOTS / 64]);
    #[inline(always)]
    fn set(&mut self, x: u32) {
        self.0[x as usize >> 6] |= 1 << (x & 63);
    }
    #[inline(always)]
    fn clear(&mut self, x: u32) {
        self.0[x as usize >> 6] &= !(1 << (x & 63));
    }
    #[inline(always)]
    fn has(&self, x: u32) -> bool {
        self.0[x as usize >> 6] >> (x & 63) & 1 == 1
    }
}

#[derive(Clone, Copy, Default)]
struct Tri {
    /// Members with `a op b = c`, and where the triple stands in their lists.
    m: [u16; 3],
    pos: [u16; 3],
    mul: bool,
}

/// A triple as one of its members sees it: the other two, which together produce the owner. In `a op a = c` the
/// owner `a` sees nobody and finds `c` in `gives`.
#[derive(Clone, Copy)]
pub struct Link {
    pub p: u16,
    pub q: u16,
    pub t: u16,
    pub gives: u16,
}

/// How a new value would relate to the set: the slots of the other two members and the shape.
#[derive(Clone, Copy)]
pub struct Rel {
    pub y: u32,
    pub z: u32,
    pub k: u8,
}
const Y_PLUS_W: u8 = 0;
const Y_PLUS_Z: u8 = 1;
const Y_TIMES_W: u8 = 2;
const Y_TIMES_Z: u8 = 3;
const W_PLUS_W: u8 = 4;
const W_TIMES_W: u8 = 5;

const MAP: usize = 1 << 12;
const BLOOM: usize = 1 << 10; // 64 Ki bits
const SAVES: usize = 8;

pub struct State<'a> {
    pub p: &'a Puzzle,
    pub limit: u64,
    pub val: Vec<u64>,
    alive: Vec<bool>,
    is_start: Vec<bool>,
    apos: Vec<u32>,
    /// Slots of the values in V, and the values themselves in the same order.
    pub al: Vec<u32>,
    pub av: Vec<Dv>,
    free: Vec<u32>,
    pub starts: Vec<u32>,
    pub one: u32,
    keys: Vec<u64>,
    slots: Vec<u32>,
    bloom: Vec<u64>,
    tri: Vec<Tri>,
    free_tri: Vec<u16>,
    pub inc: Vec<Vec<Link>>,

    // Which values can go. Bit u of `rows[v]` says that v can be produced without u.
    rows: Vec<Row>,
    rows_ok: bool,
    droppable: Row,
    may_drop: Row,
    /// The rows as they were before the values in `groups[i]` came, for undoing additions.
    saves: Vec<Vec<Row>>,
    groups: Vec<Vec<u32>>,
    sweep: Vec<u32>,
    /// Old rows, while something is only tried out.
    trail: Vec<(u16, Row)>,
    trying: bool,

    /// One-step values of the member list `pv`. It lags behind V until `sync_pairs`, so that a value added and
    /// dropped again soon after costs nothing here.
    pub pairs: PairTable,
    pv: Vec<Dv>,
    pend_add: Vec<u64>,
    pend_del: Vec<u64>,
    pub rel: Vec<Rel>,
    buf: Vec<u64>,

    // Rebuilds: one producing triple per value, without cycles.
    sup: Vec<u32>,
    sup_ok: bool,
    lost: Vec<bool>,
    lost_list: Vec<u32>,
    resup: Vec<(u32, u32)>,
    queue: Vec<u32>,
    /// While a rebuild looks at the set: its private cone counts as removed and `freed` as given.
    pub gone: Vec<bool>,
    freed: u32,
    undo: Vec<(u32, u32)>,
}

impl<'a> State<'a> {
    pub fn new(p: &'a Puzzle, values: &[u64]) -> Self {
        let n = SLOTS + 1;
        let mut s = State {
            p,
            limit: p.limit,
            val: vec![0; n],
            alive: vec![false; n],
            is_start: vec![false; n],
            apos: vec![0; n],
            al: vec![],
            av: vec![],
            free: (0..SLOTS as u32).rev().collect(),
            starts: vec![],
            one: NONE,
            keys: vec![0; MAP],
            slots: vec![0; MAP],
            bloom: vec![0; BLOOM],
            tri: vec![],
            free_tri: vec![],
            inc: vec![vec![]; n],
            rows: vec![Row::EMPTY; n],
            rows_ok: false,
            droppable: Row::EMPTY,
            may_drop: Row::EMPTY,
            saves: vec![],
            groups: vec![],
            sweep: vec![],
            trail: vec![],
            trying: false,
            pairs: PairTable::new(12),
            pv: vec![],
            pend_add: vec![],
            pend_del: vec![],
            rel: vec![],
            buf: vec![],
            sup: vec![NONE; n],
            sup_ok: false,
            lost: vec![false; n],
            lost_list: vec![],
            resup: vec![],
            queue: vec![],
            gone: vec![false; n],
            freed: NONE,
            undo: vec![],
        };
        s.lost[SLOTS] = true;
        for &v in &p.starts {
            if s.look(v) == NONE {
                s.enumerate(v);
                let x = s.add(v);
                s.is_start[x as usize] = true;
                s.may_drop.clear(x);
                s.starts.push(x);
            }
        }
        for &v in values {
            if s.look(v) == NONE && s.has_room() {
                s.enumerate(v);
                s.add(v);
            }
        }
        s
    }
    pub fn has_room(&self) -> bool {
        self.free.len() > 8
    }
    pub fn cost(&self) -> usize {
        self.al.len() - self.starts.len()
    }
    pub fn values(&self) -> Vec<u64> {
        self.al.iter().filter(|&&x| !self.is_start[x as usize]).map(|&x| self.val[x as usize]).collect()
    }
    #[inline(always)]
    pub fn is_free(&self, x: u32) -> bool {
        self.is_start[x as usize] || x == self.one
    }

    // ---- value -> slot

    #[inline(always)]
    pub fn look(&self, v: u64) -> u32 {
        let h = hash(v);
        // SAFETY: both indices are the top bits of the hash, below the array sizes.
        unsafe {
            if *self.bloom.get_unchecked((h >> 54) as usize) >> ((h >> 48) & 63) & 1 == 0 {
                return NONE;
            }
            let mut i = (h >> 52) as usize;
            loop {
                let k = *self.keys.get_unchecked(i);
                if k == v {
                    return *self.slots.get_unchecked(i);
                }
                if k == 0 {
                    return NONE;
                }
                i = (i + 1) & (MAP - 1);
            }
        }
    }
    fn map_put(&mut self, v: u64, x: u32) {
        let h = hash(v);
        self.bloom[(h >> 54) as usize] |= 1 << ((h >> 48) & 63);
        let mut i = (h >> 52) as usize;
        while self.keys[i] != 0 {
            i = (i + 1) & (MAP - 1);
        }
        self.keys[i] = v;
        self.slots[i] = x;
    }
    fn map_del(&mut self, v: u64) {
        let h = hash(v);
        let bit = h >> 48;
        if !self.av.iter().any(|d| d.v != v && hash(d.v) >> 48 == bit) {
            self.bloom[(h >> 54) as usize] &= !(1 << (bit & 63));
        }
        let mut i = (h >> 52) as usize;
        while self.keys[i] != v {
            i = (i + 1) & (MAP - 1);
        }
        let mut j = i;
        loop {
            j = (j + 1) & (MAP - 1);
            if self.keys[j] == 0 {
                break;
            }
            let k = (hash(self.keys[j]) >> 52) as usize;
            if (j.wrapping_sub(k) & (MAP - 1)) >= (j.wrapping_sub(i) & (MAP - 1)) {
                self.keys[i] = self.keys[j];
                self.slots[i] = self.slots[j];
                i = j;
            }
        }
        self.keys[i] = 0;
    }

    // ---- triples

    fn add_tri(&mut self, a: u32, b: u32, c: u32, mul: bool) {
        let (a, b, c) = (a as u16, b as u16, c as u16);
        let t = self.free_tri.pop().unwrap_or_else(|| {
            self.tri.push(Tri::default());
            (self.tri.len() - 1) as u16
        });
        let at = |s: &Self, x: u16| s.inc[x as usize].len() as u16;
        let mut tr = Tri { m: [a, b, c], pos: [0; 3], mul };
        let mut link = |s: &mut Self, i: usize, p, q, gives| {
            tr.pos[i] = at(s, tr.m[i]);
            s.inc[tr.m[i] as usize].push(Link { p, q, t, gives });
        };
        if a == b {
            link(self, 0, NOBODY, NOBODY, c);
        } else {
            link(self, 0, b, c, NOBODY);
            link(self, 1, a, c, NOBODY);
        }
        link(self, 2, a, b, NOBODY);
        self.tri[t as usize] = tr;
    }
    fn unlink(&mut self, x: u16, pos: u16) {
        self.inc[x as usize].swap_remove(pos as usize);
        if let Some(l) = self.inc[x as usize].get(pos as usize) {
            let t = &mut self.tri[l.t as usize];
            let i = t.m.iter().position(|&m| m == x).unwrap();
            t.pos[i] = pos;
        }
    }
    fn del_tri(&mut self, id: u16) {
        for i in 0..3 {
            let t = self.tri[id as usize];
            if i != 1 || t.m[1] != t.m[0] {
                self.unlink(t.m[i], t.pos[i]);
            }
        }
        self.free_tri.push(id);
    }
    /// `a op b` recipes for the value in slot `x`: operator and operand slots.
    pub fn recipes(&self, x: u32) -> impl Iterator<Item = (u8, u32, u32)> + '_ {
        self.inc[x as usize].iter().filter(|l| l.gives == NOBODY).map(move |l| {
            let Tri { m: [a, b, c], mul, .. } = self.tri[l.t as usize];
            let (a, b, c) = (a as u32, b as u32, c as u32);
            if c == x {
                (if mul { b'*' } else { b'+' }, a, b)
            } else {
                (if mul { b'/' } else { b'-' }, c, if a == x { b } else { a })
            }
        })
    }

    /// Fills `rel` with every relation of the value `w` (not in V) to pairs of V.
    pub fn enumerate(&mut self, w: u64) {
        let mut rel = std::mem::take(&mut self.rel);
        rel.clear();
        let room = self.limit - w;
        for (i, d) in self.av.iter().enumerate() {
            let y = d.v;
            if y <= room {
                let z = self.look(w + y);
                if z != NONE {
                    rel.push(Rel { y: self.al[i], z, k: Y_PLUS_W });
                }
            }
            if w > y {
                let e = w - y;
                if e >= y {
                    let z = self.look(e);
                    if z != NONE {
                        rel.push(Rel { y: self.al[i], z, k: Y_PLUS_Z });
                    }
                }
                if y > 1 {
                    if let Some(q) = d.div(w) {
                        if q >= y {
                            let z = self.look(q);
                            if z != NONE {
                                rel.push(Rel { y: self.al[i], z, k: Y_TIMES_Z });
                            }
                        }
                    }
                }
            }
            if w <= d.lim && w > 1 && y > 1 {
                let z = self.look(w * y);
                if z != NONE {
                    rel.push(Rel { y: self.al[i], z, k: Y_TIMES_W });
                }
            }
        }
        if w <= room {
            let z = self.look(w + w);
            if z != NONE {
                rel.push(Rel { y: NONE, z, k: W_PLUS_W });
            }
        }
        if w > 1 && w <= self.limit / w {
            let z = self.look(w * w);
            if z != NONE {
                rel.push(Rel { y: NONE, z, k: W_TIMES_W });
            }
        }
        self.rel = rel;
    }

    /// Can `w` be produced from V in one instruction? Uses `rel` from `enumerate(w)`.
    pub fn rel_derives(&self, w: u64) -> bool {
        w == 1 || self.rel.iter().any(|r| r.k < W_PLUS_W)
    }

    /// Adds `w` to V; `rel` must come from `enumerate(w)`.
    pub fn add(&mut self, w: u64) -> u32 {
        let x = self.free.pop().expect("too many values");
        let i = x as usize;
        self.val[i] = w;
        self.alive[i] = true;
        self.is_start[i] = false;
        self.apos[i] = self.al.len() as u32;
        self.al.push(x);
        self.av.push(Dv::new(w, self.limit));
        self.map_put(w, x);
        if w == 1 {
            self.one = x;
        }
        if self.p.targets.binary_search(&w).is_err() {
            self.may_drop.set(x);
        }
        let rel = std::mem::take(&mut self.rel);
        for r in &rel {
            match r.k {
                Y_PLUS_W => self.add_tri(r.y, x, r.z, false),
                Y_PLUS_Z => self.add_tri(r.y, r.z, x, false),
                Y_TIMES_W => self.add_tri(r.y, x, r.z, true),
                Y_TIMES_Z => self.add_tri(r.y, r.z, x, true),
                W_PLUS_W => self.add_tri(x, x, r.z, false),
                _ => self.add_tri(x, x, r.z, true),
            }
        }
        self.rel = rel;
        self.sup_ok = false;
        self.queue_add(w);
        self.rows_after_add(x);
        x
    }
    /// Removes the value in slot `x`, needed or not.
    pub fn remove(&mut self, x: u32) {
        while let Some(l) = self.inc[x as usize].last() {
            self.del_tri(l.t);
        }
        let v = self.val[x as usize];
        self.map_del(v);
        let p = self.apos[x as usize] as usize;
        self.al.swap_remove(p);
        self.av.swap_remove(p);
        if p < self.al.len() {
            self.apos[self.al[p] as usize] = p as u32;
        }
        self.alive[x as usize] = false;
        self.may_drop.clear(x);
        if x == self.one {
            self.one = NONE;
        }
        self.free.push(x);
        self.sup_ok = false;
        self.queue_del(v);
        self.rows_after_remove(x);
    }

    // ---- which values can go

    /// Everything the triples of `v` say about producing it.
    #[inline(always)]
    fn pull(&self, v: u32) -> Row {
        let mut a = Row::EMPTY;
        for l in &self.inc[v as usize] {
            // SAFETY: links hold slots or NOBODY, all below the length of `rows`.
            let (p, q) = unsafe { (self.rows.get_unchecked(l.p as usize), self.rows.get_unchecked(l.q as usize)) };
            for i in 0..a.0.len() {
                a.0[i] |= p.0[i] & q.0[i];
            }
        }
        a
    }
    /// Adds what is known about `y`; queues it if that is news.
    #[inline(always)]
    fn relax(&mut self, y: u16, g: Row) {
        let r = &mut self.rows[y as usize];
        let old = *r;
        let mut news = 0;
        let mut g = g;
        g.0[(y as usize >> 6) & (g.0.len() - 1)] &= !(1 << (y & 63));
        for i in 0..g.0.len() {
            news |= g.0[i] & !r.0[i];
            r.0[i] |= g.0[i];
        }
        if news != 0 {
            if self.trying {
                self.trail.push((y, old));
            }
            self.queue.push(y as u32);
        }
    }
    fn spread(&mut self) {
        while let Some(v) = self.queue.pop() {
            for i in 0..self.inc[v as usize].len() {
                let l = self.inc[v as usize][i];
                let r = self.rows[v as usize];
                if l.gives != NOBODY {
                    self.relax(l.gives, r);
                    continue;
                }
                let (mut p, mut q) = (self.rows[l.q as usize], self.rows[l.p as usize]);
                for i in 0..r.0.len() {
                    p.0[i] &= r.0[i];
                    q.0[i] &= r.0[i];
                }
                self.relax(l.p, p);
                self.relax(l.q, q);
            }
        }
    }
    /// Would `w` make any other value droppable? Uses `rel` from `enumerate(w)`; V stays as it is. If not, `w` would
    /// only sit there until it is dropped again, which is what happens to nearly all of them.
    pub fn would_free(&mut self, w: u64) -> bool {
        if w == 1 || !self.rows_ok {
            return true;
        }
        let rel = std::mem::take(&mut self.rel);
        self.trying = true;
        self.trail.clear();
        self.queue.clear();
        let and = |a: &Row, b: &Row| Row(std::array::from_fn(|i| a.0[i] & b.0[i]));
        let mut own = Row::EMPTY;
        loop {
            let mut g = own;
            for r in rel.iter().filter(|r| r.k < W_PLUS_W) {
                let a = and(&self.rows[r.y as usize], &self.rows[r.z as usize]);
                g.0.iter_mut().zip(a.0).for_each(|(g, a)| *g |= a);
            }
            if g.0 == own.0 {
                break;
            }
            own = g;
            for r in &rel {
                if r.k < W_PLUS_W {
                    let (a, b) = (and(&own, &self.rows[r.z as usize]), and(&own, &self.rows[r.y as usize]));
                    self.relax(r.y as u16, a);
                    self.relax(r.z as u16, b);
                } else {
                    self.relax(r.z as u16, own);
                }
            }
            if self.queue.is_empty() {
                break;
            }
            self.spread();
        }
        self.trying = false;
        self.rel = rel;
        if self.trail.is_empty() {
            return false;
        }
        let before = self.droppable;
        self.count_droppable();
        let more = (0..before.0.len()).any(|i| self.droppable.0[i] & !before.0[i] != 0);
        self.droppable = before;
        while let Some((y, old)) = self.trail.pop() {
            self.rows[y as usize] = old;
        }
        more
    }
    /// Updates the rows for `new` values already linked into V.
    fn rows_extend(&mut self, new: &[u32]) {
        for &v in &self.al {
            for &x in new {
                self.rows[v as usize].set(x);
            }
        }
        for &x in new {
            self.rows[x as usize] = Row::EMPTY;
        }
        self.queue.clear();
        for &x in new {
            if x == self.one {
                self.rows[x as usize] = Row::FULL;
                self.rows[x as usize].clear(x);
                self.queue.push(x);
            } else {
                let r = self.pull(x);
                self.relax(x as u16, r);
            }
        }
        self.spread();
        self.count_droppable();
    }
    fn rows_after_add(&mut self, x: u32) {
        if !self.rows_ok {
            return;
        }
        if self.groups.len() < SAVES {
            let d = self.groups.len();
            if self.saves.len() == d {
                self.saves.push(vec![Row::EMPTY; SLOTS]);
            }
            for &v in &self.al {
                self.saves[d][v as usize] = self.rows[v as usize];
            }
            self.groups.push(vec![x]);
        } else {
            self.groups[SAVES - 1].push(x);
        }
        self.rows_extend(&[x]);
    }
    fn rows_after_remove(&mut self, x: u32) {
        if !self.rows_ok {
            return;
        }
        let Some(d) = self.groups.iter().rposition(|g| g.contains(&x)) else {
            self.rows_ok = false;
            return;
        };
        let again: Vec<u32> = self.groups.drain(d..).flatten().filter(|&y| y != x).collect();
        for &v in &self.al {
            self.rows[v as usize] = self.saves[d][v as usize];
        }
        if again.is_empty() {
            self.count_droppable();
        } else {
            self.rows_extend(&again);
            self.groups.push(again);
        }
    }
    fn rows_from_scratch(&mut self) {
        let mut todo: Vec<u32> = Vec::with_capacity(self.al.len());
        let mut seen = [false; SLOTS];
        for &v in &self.al {
            self.rows[v as usize] = Row::EMPTY;
        }
        for &v in &self.starts {
            self.rows[v as usize] = Row::FULL;
            seen[v as usize] = true;
        }
        if self.one != NONE && !self.is_start[self.one as usize] {
            self.rows[self.one as usize] = Row::FULL;
            self.rows[self.one as usize].clear(self.one);
            seen[self.one as usize] = true;
        }
        for &v in self.sweep.iter().chain(&self.al) {
            if self.alive[v as usize] && !seen[v as usize] {
                seen[v as usize] = true;
                todo.push(v);
            }
        }
        // Sweeps from below until nothing changes; next time in the order of the last change, which needs few sweeps.
        let mut last = [0u8; SLOTS];
        for round in 1u8.. {
            let mut any = false;
            for &v in &todo {
                let mut a = self.pull(v);
                a.clear(v);
                let r = &mut self.rows[v as usize];
                let mut news = 0;
                for i in 0..a.0.len() {
                    news |= a.0[i] & !r.0[i];
                    r.0[i] |= a.0[i];
                }
                if news != 0 {
                    any = true;
                    last[v as usize] = round.min(15);
                }
            }
            if !any {
                break;
            }
        }
        self.sweep.clear();
        for k in 0..16 {
            self.sweep.extend(todo.iter().filter(|&&v| last[v as usize] == k));
        }
        self.groups.clear();
        self.rows_ok = true;
        self.count_droppable();
    }
    /// u can go if every other value can be produced without it: its column has a single 0, its own.
    fn count_droppable(&mut self) {
        let (mut once, mut twice) = (Row::EMPTY, Row::EMPTY);
        for &v in &self.al {
            let r = &self.rows[v as usize];
            for i in 0..r.0.len() {
                twice.0[i] |= once.0[i] & !r.0[i];
                once.0[i] |= !r.0[i];
            }
        }
        for i in 0..once.0.len() {
            self.droppable.0[i] = self.may_drop.0[i] & !twice.0[i];
        }
    }
    /// Number of values that could be removed (one of them, not all together).
    pub fn spares(&mut self) -> usize {
        if !self.rows_ok {
            self.rows_from_scratch();
        }
        self.droppable.0.iter().map(|w| w.count_ones() as usize).sum()
    }
    pub fn can_drop(&mut self, x: u32) -> bool {
        self.spares() > 0 && self.droppable.has(x)
    }
    /// A random one of the `n = spares()` values that can go.
    pub fn pick_spare(&self, n: usize, rng: &mut Rng) -> u32 {
        let mut r = rng.below(n) as u32;
        for (i, &w) in self.droppable.0.iter().enumerate() {
            let c = w.count_ones();
            if r < c {
                let mut w = w;
                for _ in 0..r {
                    w &= w - 1;
                }
                return i as u32 * 64 + w.trailing_zeros();
            }
            r -= c;
        }
        unreachable!()
    }
    /// Drops values in random order until all that are left are needed.
    pub fn prune(&mut self, rng: &mut Rng) {
        loop {
            let n = self.spares();
            if n == 0 {
                return;
            }
            let x = self.pick_spare(n, rng);
            self.remove(x);
        }
    }

    // ---- pairs

    /// Every value one instruction away from the pair (`w`, something in `pv`); `w` itself must be in `pv`.
    fn pair_keys(&mut self, w: u64) {
        self.buf.clear();
        let dw = Dv::new(w, self.limit);
        let room = self.limit - w;
        for d in &self.pv {
            let y = d.v;
            if y <= room {
                self.buf.push(w + y);
            }
            if w > y {
                self.buf.push(w - y);
                if y > 1 {
                    if let Some(q) = d.div(w) {
                        self.buf.push(q);
                    }
                }
            } else if y > w {
                self.buf.push(y - w);
                if w > 1 {
                    if let Some(q) = dw.div(y) {
                        self.buf.push(q);
                    }
                }
            }
            if w <= d.lim && w > 1 && y > 1 {
                self.buf.push(w * y);
            }
        }
    }
    fn queue_add(&mut self, w: u64) {
        match self.pend_del.iter().position(|&v| v == w) {
            Some(i) => drop(self.pend_del.swap_remove(i)),
            None => self.pend_add.push(w),
        }
    }
    fn queue_del(&mut self, w: u64) {
        match self.pend_add.iter().position(|&v| v == w) {
            Some(i) => drop(self.pend_add.swap_remove(i)),
            None => self.pend_del.push(w),
        }
    }
    /// Brings `pairs` up to date with V. Needed before looking at `pairs`.
    pub fn sync_pairs(&mut self) {
        while let Some(w) = self.pend_del.pop() {
            self.pair_keys(w);
            self.pairs.remove_all(&self.buf);
            let i = self.pv.iter().position(|d| d.v == w).unwrap();
            self.pv.swap_remove(i);
        }
        while let Some(w) = self.pend_add.pop() {
            self.pv.push(Dv::new(w, self.limit));
            self.pair_keys(w);
            self.pairs.add_all(&self.buf);
        }
    }

    // ---- rebuilds

    /// Chooses a producing triple for every value, at random but without cycles. False if V is not a program.
    pub fn pick_supports(&mut self, rng: &mut Rng) -> bool {
        if self.sup_ok {
            return true;
        }
        for &x in &self.al {
            self.lost[x as usize] = true;
            self.sup[x as usize] = NONE;
        }
        self.queue.clear();
        self.queue.extend(&self.starts);
        if self.one != NONE && !self.is_start[self.one as usize] {
            self.queue.push(self.one);
        }
        for &x in &self.queue {
            self.lost[x as usize] = false;
        }
        let mut done = self.queue.len();
        while !self.queue.is_empty() {
            let i = rng.below(self.queue.len());
            let v = self.queue.swap_remove(i);
            for l in &self.inc[v as usize] {
                let y = if l.gives != NOBODY {
                    l.gives
                } else if self.lost[l.p as usize] {
                    if self.lost[l.q as usize] {
                        continue;
                    }
                    l.p
                } else {
                    l.q
                } as usize;
                if self.lost[y] {
                    self.lost[y] = false;
                    self.sup[y] = l.t as u32;
                    self.queue.push(y as u32);
                    done += 1;
                }
            }
        }
        for &x in &self.al {
            self.lost[x as usize] = false;
        }
        self.sup_ok = done == self.al.len();
        self.sup_ok
    }

    /// Marks what is supported through `u` as lost, then re-derives what it can without `u`. True if nothing stays
    /// lost; `resup` holds the new supports.
    fn survives_without(&mut self, u: u32) -> bool {
        let mut l = std::mem::take(&mut self.lost_list);
        l.clear();
        self.resup.clear();
        l.push(u);
        self.lost[u as usize] = true;
        let mut h = 0;
        while h < l.len() {
            for e in &self.inc[l[h] as usize] {
                for y in [e.p, e.q, e.gives] {
                    let i = y as usize;
                    if y != NOBODY && self.sup[i] == e.t as u32 && !self.lost[i] && y as u32 != self.freed {
                        self.lost[i] = true;
                        l.push(y as u32);
                    }
                }
            }
            h += 1;
        }
        self.queue.clear();
        for &x in &l[1..] {
            if !self.lost[x as usize] {
                continue;
            }
            if let Some(e) = self.inc[x as usize].iter().find(|e| !self.lost[e.p as usize] && !self.lost[e.q as usize]) {
                self.lost[x as usize] = false;
                self.resup.push((x, e.t as u32));
                self.queue.push(x);
            }
            while let Some(v) = self.queue.pop() {
                for e in &self.inc[v as usize] {
                    let y = if e.gives != NOBODY {
                        e.gives
                    } else if self.lost[e.p as usize] != self.lost[e.q as usize] {
                        if self.lost[e.p as usize] {
                            e.p
                        } else {
                            e.q
                        }
                    } else {
                        continue;
                    };
                    let i = y as usize;
                    if self.lost[i] && y as u32 != u && !self.gone[i] {
                        self.lost[i] = false;
                        self.resup.push((y as u32, e.t as u32));
                        self.queue.push(y as u32);
                    }
                }
            }
        }
        for &x in &l {
            self.lost[x as usize] = false;
        }
        let ok = l.len() - 1 == self.resup.len();
        self.lost_list = l;
        ok
    }

    /// The values that exist only for `x`: what could be dropped, one after another, if `x` were given.
    /// They stay marked (`gone`) until `release_cone`.
    pub fn private_cone(&mut self, x: u32, cap: usize, rng: &mut Rng, cone: &mut Vec<u32>) {
        cone.clear();
        self.undo.clear();
        self.freed = x;
        let mut todo: Vec<u32> = vec![];
        let above = |s: &Self, t: u32, todo: &mut Vec<u32>| {
            if t != NONE {
                todo.extend(s.tri[t as usize].m.iter().map(|&m| m as u32));
            }
        };
        above(self, self.sup[x as usize], &mut todo);
        while !todo.is_empty() && cone.len() < cap {
            let i = rng.below(todo.len());
            let r = todo.swap_remove(i);
            if r == x || self.gone[r as usize] || !self.may_drop.has(r) || !self.survives_without(r) {
                continue;
            }
            for i in 0..self.resup.len() {
                let (y, t) = self.resup[i];
                let old = self.sup[y as usize];
                self.undo.push((y, old));
                above(self, old, &mut todo);
                self.sup[y as usize] = t;
            }
            above(self, self.sup[r as usize], &mut todo);
            self.lost[r as usize] = true;
            self.gone[r as usize] = true;
            cone.push(r);
        }
    }
    pub fn release_cone(&mut self, cone: &[u32]) {
        while let Some((y, t)) = self.undo.pop() {
            self.sup[y as usize] = t;
        }
        for &r in cone {
            self.lost[r as usize] = false;
            self.gone[r as usize] = false;
        }
        self.freed = NONE;
    }
    /// Marks in `inside` what can be produced without `freed` and the marked cone.
    pub fn closure_without_cone(&mut self, inside: &mut Vec<bool>) {
        inside.clear();
        inside.resize(SLOTS + 1, false);
        self.queue.clear();
        self.queue.extend(&self.starts);
        let one = self.one;
        if one != NONE && !self.is_start[one as usize] && !self.gone[one as usize] && one != self.freed {
            self.queue.push(one);
        }
        for &x in &self.queue {
            inside[x as usize] = true;
        }
        while let Some(v) = self.queue.pop() {
            for l in &self.inc[v as usize] {
                let y = if l.gives != NOBODY {
                    l.gives
                } else if inside[l.p as usize] {
                    l.q
                } else if inside[l.q as usize] {
                    l.p
                } else {
                    continue;
                } as usize;
                if !inside[y] && y as u32 != self.freed && !self.gone[y] {
                    inside[y] = true;
                    self.queue.push(y as u32);
                }
            }
        }
    }

    /// Slow check of every invariant, for tests.
    #[cfg(test)]
    pub fn check(&mut self) -> Result<(), String> {
        use std::collections::{HashMap, HashSet};
        self.sync_pairs();
        let mut want: HashMap<u64, u32> = HashMap::new();
        let vs: Vec<u64> = self.av.iter().map(|d| d.v).collect();
        let set: HashSet<u64> = vs.iter().copied().collect();
        let mut triples: Vec<[u64; 3]> = vec![];
        for (i, &a) in vs.iter().enumerate() {
            for &b in &vs[..=i] {
                let (lo, hi) = (a.min(b), a.max(b));
                let mut rs = vec![];
                if lo <= self.limit - hi {
                    rs.push(lo + hi);
                }
                if lo > 1 && hi <= self.limit / lo {
                    rs.push(lo * hi);
                }
                triples.extend(rs.iter().filter(|r| set.contains(r)).map(|&r| [lo, hi, r]));
                if hi > lo {
                    rs.push(hi - lo);
                    if lo > 1 && hi % lo == 0 {
                        rs.push(hi / lo);
                    }
                }
                for r in rs {
                    *want.entry(r).or_default() += 1;
                }
            }
        }
        if want.len() != self.pairs.used || want.iter().any(|(k, c)| self.pairs.count(*k) != *c) {
            return Err("pair table".into());
        }
        if self.pairs.cand.len() != want.values().filter(|c| **c >= 2).count() {
            return Err("candidate list".into());
        }
        if self.tri.len() - self.free_tri.len() != triples.len() {
            return Err(format!("{} triples, expected {}", self.tri.len() - self.free_tri.len(), triples.len()));
        }
        let reach = |without: u64| {
            let mut got: HashSet<u64> = self.p.starts.iter().copied().collect();
            if set.contains(&1) && without != 1 {
                got.insert(1);
            }
            loop {
                let before = got.len();
                for t in &triples {
                    for i in 0..3 {
                        let rest: Vec<u64> = (0..3).filter(|&j| j != i).map(|j| t[j]).collect();
                        if t[i] != without && !rest.contains(&t[i]) && rest.iter().all(|r| got.contains(r)) {
                            got.insert(t[i]);
                        }
                    }
                }
                if got.len() == before {
                    return got.len();
                }
            }
        };
        if reach(0) != set.len() {
            return Err("V is not closed".into());
        }
        for i in 0..self.al.len() {
            let (x, v) = (self.al[i], vs[i]);
            let free = !self.p.starts.contains(&v) && !self.p.targets.contains(&v) && reach(v) == set.len() - 1;
            self.spares();
            if free != self.droppable.has(x) {
                return Err(format!("{v}: droppable should be {free}"));
            }
        }
        Ok(())
    }
}

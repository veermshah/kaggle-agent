//! Fault-line composition (the idea is Chris Deotte's "multi-gadget fault DP", written here from its
//! description). A box of side K + f is filled by an upright lattice anchored bottom-left and a second one
//! anchored top-right, shifted by (f, f). They meet along a staircase from the top-left to the bottom-right
//! corner, and on it sit gadgets: w x h blocks holding w*h + dm squares in (w+f) x (h+f). So
//! n = K*K + sum(dm), with sum(w) = sum(h) = K. Neighbouring gadgets share one f x f cell, which at least one
//! of them must leave empty; `Pack::keep` records who does.
use crate::geom::{Pack, Sq};

pub const KM: usize = 31;
pub const DM: usize = 44;

#[derive(Clone, Copy, PartialEq)]
enum Turn {
    Same,
    Rot,
    Flip,
    FlipRot,
}

/// A gadget in one orientation, pointing into the list it came from.
#[derive(Clone, Copy)]
struct Piece {
    w: usize,
    h: usize,
    dm: usize,
    f: f64,
    tl: bool,
    br: bool,
    id: usize,
    turn: Turn,
}

fn turned(g: &Pack, t: Turn) -> Pack {
    match t {
        Turn::Same => g.clone(),
        Turn::Rot => g.rotate(),
        Turn::Flip => g.transpose(),
        Turn::FlipRot => g.transpose().rotate(),
    }
}

pub struct Plan {
    val: Vec<f64>,
    from: Vec<(u32, u32)>, // previous state, piece + 1 (0: a step without a gadget)
    pieces: Vec<Piece>,
}

const STATES: usize = (KM + 1) * (KM + 1) * (DM + 1) * 2;

fn at(x: usize, y: usize, d: usize, clean: bool) -> usize {
    ((x * (KM + 1) + y) * (DM + 1) + d) * 2 + clean as usize
}

impl Plan {
    pub fn new(gadgets: &[Pack]) -> Plan {
        let mut pieces = vec![];
        for (id, g) in gadgets.iter().enumerate() {
            let (w, h) = (g.w as usize, g.h as usize);
            let dm = g.sq.len() - w * h;
            if dm == 0 || dm > DM || g.f >= 1.0 || w > KM || h > KM {
                continue;
            }
            for turn in [Turn::Same, Turn::Rot, Turn::Flip, Turn::FlipRot] {
                let flip = matches!(turn, Turn::Flip | Turn::FlipRot);
                let rot = matches!(turn, Turn::Rot | Turn::FlipRot);
                if (rot && g.keep.0 == g.keep.1) || (flip && w == h) {
                    continue;
                }
                let k = if flip != rot { (g.keep.1, g.keep.0) } else { g.keep };
                let (w, h) = if flip { (h, w) } else { (w, h) };
                pieces.push(Piece { w, h, dm, f: g.f, tl: k.0, br: k.1, id, turn });
            }
        }
        // Drop pieces beaten by a smaller, denser or cleaner one.
        let all = pieces.clone();
        pieces.retain(|p| {
            !all.iter().any(|q| {
                q.w <= p.w && q.h <= p.h && q.dm >= p.dm && q.tl >= p.tl && q.br >= p.br && q.f <= p.f
                    && (q.w < p.w || q.h < p.h || q.dm > p.dm || q.tl > p.tl || q.br > p.br || q.f < p.f)
            })
        });
        let mut plan = Plan { val: vec![f64::MAX; STATES], from: vec![(0, 0); STATES], pieces };
        plan.val[at(0, 0, 0, true)] = 0.0;
        for x in 0..=KM {
            for y in 0..=KM {
                for clean in [false, true] {
                    for d in (0..DM).rev() {
                        plan.relax(at(x, y, d + 1, clean), at(x, y, d, clean), 0.0, 0);
                    }
                }
                for d in 0..=DM {
                    for clean in [true, false] {
                        let s = at(x, y, d, clean);
                        if plan.val[s] == f64::MAX {
                            continue;
                        }
                        if x < KM {
                            plan.relax(s, at(x + 1, y, d, true), 0.0, 0);
                        }
                        if y < KM {
                            plan.relax(s, at(x, y + 1, d, true), 0.0, 0);
                        }
                        for i in 0..plan.pieces.len() {
                            let p = plan.pieces[i];
                            if x + p.w <= KM && y + p.h <= KM && d + p.dm <= DM && (clean || p.tl) {
                                plan.relax(s, at(x + p.w, y + p.h, d + p.dm, p.br), p.f, i as u32 + 1);
                            }
                        }
                    }
                }
            }
        }
        plan
    }

    fn relax(&mut self, a: usize, b: usize, f: f64, piece: u32) {
        let v = self.val[a].max(f);
        if v < self.val[b] {
            self.val[b] = v;
            self.from[b] = (a as u32, piece);
        }
    }

    /// Smallest fraction this set of gadgets reaches for n = K*K + d.
    pub fn best(&self, k: usize, d: usize) -> f64 {
        if d > DM {
            return 1.0;
        }
        self.val[at(k, k, d, true)].min(self.val[at(k, k, d, false)]).min(1.0)
    }

    /// Largest fraction at which a (w, h, dm) gadget would still improve some puzzle whose present
    /// fraction is `now[k][d]`, and the score it could win there per unit of side.
    pub fn need(&self, w: usize, h: usize, dm: usize, keep: (bool, bool), now: &dyn Fn(usize, usize) -> f64) -> (f64, usize) {
        let mut best = (0.0, 0);
        for k in w.max(h)..=KM {
            for d in dm..=DM.min(2 * k) {
                let cur = now(k, d);
                if cur <= best.0 {
                    continue;
                }
                let rest = |c| self.val[at(k - w, k - h, d - dm, c)].min(self.val[at(k - h, k - w, d - dm, c)]);
                let r = if keep.0 || keep.1 { rest(true).min(rest(false)) } else { rest(true) };
                if r < cur - 1e-9 {
                    best = (cur, k * k + d);
                }
            }
        }
        best
    }

    /// Build the packing for n = K*K + d.
    pub fn build(&self, k: usize, d: usize, gadgets: &[Pack]) -> Option<Pack> {
        let mut s = [at(k, k, d, true), at(k, k, d, false)].into_iter().min_by(|a, b| self.val[*a].total_cmp(&self.val[*b]))?;
        let f = self.val[s];
        if f >= 1.0 {
            return None;
        }
        let mut sq = vec![];
        while s != at(0, 0, 0, true) {
            let (prev, piece) = self.from[s];
            let xy = |s: usize| (s / 2 / (DM + 1) / (KM + 1), s / 2 / (DM + 1) % (KM + 1));
            let ((x, y), (x1, y1)) = (xy(prev as usize), xy(s));
            let low = (k - y1) as f64;
            if piece > 0 {
                let p = self.pieces[piece as usize - 1];
                let g = turned(&gadgets[p.id], p.turn);
                let slack = f - g.f;
                // A kept corner must stay clear of the larger cell: push the gadget away from it.
                let (ox, oy) = (x as f64 + if p.tl { slack } else { 0.0 }, low + if p.br { slack } else { 0.0 });
                sq.extend(g.sq.iter().map(|s| Sq { x: s.x + ox, y: s.y + oy, a: s.a }));
            }
            for c in x..x1 {
                for r in 0..k - y1 {
                    sq.push(Sq { x: c as f64 + 0.5, y: r as f64 + 0.5, a: 0.0 });
                }
                for r in k - y..k {
                    sq.push(Sq { x: c as f64 + 0.5 + f, y: r as f64 + 0.5 + f, a: 0.0 });
                }
            }
            s = prev as usize;
        }
        // Dominated steps may leave spare squares; drop tilted ones first.
        let n = k * k + d;
        if sq.len() < n {
            return None;
        }
        sq.sort_by(|a, b| a.a.abs().total_cmp(&b.a.abs()));
        sq.truncate(n);
        Some(Pack { w: k as f64, h: k as f64, f, keep: (false, false), sq })
    }
}

/// Every useful rectangle of a packing with fraction f: for corners on either lattice, count the squares
/// that lie inside (w+f) x (h+f). Returns (w, h, dm, x0, y0).
pub fn crops(p: &Pack) -> Vec<(usize, usize, usize, f64, f64)> {
    let k = p.w as usize;
    let mut out = vec![];
    let e: Vec<f64> = p.sq.iter().map(|s| crate::geom::half(s.a)).collect();
    let eps = 1e-9;
    let anchors: Vec<f64> = (0..k).flat_map(|i| [i as f64, i as f64 + p.f]).collect();
    let mut cnt = vec![0i32; (k + 2) * (k + 2)];
    for &x0 in &anchors {
        for &y0 in &anchors {
            cnt.iter_mut().for_each(|c| *c = 0);
            for (s, e) in p.sq.iter().zip(&e) {
                if s.x - e < x0 - eps || s.y - e < y0 - eps {
                    continue;
                }
                let w = (s.x + e - x0 - p.f - eps).ceil().max(0.0) as usize;
                let h = (s.y + e - y0 - p.f - eps).ceil().max(0.0) as usize;
                if w <= k && h <= k {
                    cnt[w * (k + 2) + h] += 1;
                }
            }
            for w in 0..=k {
                for h in 0..=k {
                    let g = |a: usize, b: usize| cnt[a * (k + 2) + b];
                    let mut v = g(w, h);
                    if w > 0 {
                        v += g(w - 1, h);
                    }
                    if h > 0 {
                        v += g(w, h - 1);
                    }
                    if w > 0 && h > 0 {
                        v -= g(w - 1, h - 1);
                    }
                    cnt[w * (k + 2) + h] = v;
                    if v > (w * h) as i32 && x0 + w as f64 <= k as f64 + eps && y0 + h as f64 <= k as f64 + eps {
                        out.push((w, h, v as usize - w * h, x0, y0));
                    }
                }
            }
        }
    }
    out
}

/// Cut one rectangle found by `crops`, and note which corner cells it leaves empty.
pub fn cut(p: &Pack, w: usize, h: usize, x0: f64, y0: f64) -> Pack {
    let (x1, y1) = (x0 + w as f64 + p.f + 1e-9, y0 + h as f64 + p.f + 1e-9);
    let sq = p
        .sq
        .iter()
        .filter(|s| {
            let e = crate::geom::half(s.a);
            s.x - e >= x0 - 1e-9 && s.y - e >= y0 - 1e-9 && s.x + e <= x1 && s.y + e <= y1
        })
        .map(|s| Sq { x: s.x - x0, y: s.y - y0, a: s.a })
        .collect();
    let mut g = Pack { w: w as f64, h: h as f64, f: p.f, keep: (false, false), sq };
    let empty = |g: &Pack, cx: f64, cy: f64| g.sq.iter().all(|s| crate::geom::box_gap(s, cx + g.f / 2.0, cy + g.f / 2.0, g.f / 2.0, g.f / 2.0) > -1e-9);
    g.keep = (empty(&g, 0.0, g.h), empty(&g, g.w, 0.0));
    g
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strip;
    use std::f64::consts::FRAC_PI_4;

    #[test]
    fn two_gadgets_make_a_valid_packing() {
        let mut gs = vec![];
        for keep in [(false, false), (true, false)] {
            for f in [0.72, 0.83, 0.95] {
                let sh = strip::Shape { w: 2, h: 2, f, keep };
                let sh3 = strip::Shape { w: 3, h: 3, f, keep };
                for s in [&sh, &sh3] {
                    for ph in strip::phases(s, FRAC_PI_4) {
                        let g = strip::build(s, FRAC_PI_4, ph, 0.0, true).1.unwrap();
                        if g.sq.len() > s.w * s.h {
                            gs.push(g);
                        }
                    }
                }
            }
        }
        let plan = Plan::new(&gs);
        for k in 2..=8 {
            for d in 1..=4 {
                if let Some(p) = plan.build(k, d, &gs) {
                    assert_eq!(p.sq.len(), k * k + d);
                    assert!(p.min_gap() > -1e-9, "K {k} d {d}: {}", p.min_gap());
                }
            }
        }
        assert!(plan.best(5, 2) < 0.96);
    }
}

//! Sequential linear programming: linearise every near contact, minimise the side inside a trust region,
//! accept the step if the true merit improves. At a jammed packing the LP vertex pins every contact, so the
//! last steps converge quadratically.
use crate::geom::{fold, gap, half, near_pairs, Pack, Sq};
use clarabel::algebra::CscMatrix;
use clarabel::solver::{DefaultSettingsBuilder, DefaultSolver, IPSolver, SolverStatus, SupportedConeT};

const NONE: usize = usize::MAX;

struct Rows {
    i: Vec<usize>,
    j: Vec<usize>,
    v: Vec<f64>,
    b: Vec<f64>,
}

impl Rows {
    /// Adds g + J d + t >= 0, written as -J d - t <= g.
    fn add(&mut self, g: f64, terms: &[(usize, f64)]) {
        let r = self.b.len();
        for &(c, v) in terms {
            if c != NONE && v != 0.0 {
                self.i.push(r);
                self.j.push(c);
                self.v.push(-v);
            }
        }
        self.b.push(g);
    }
}

fn corners(s: &Sq) -> [(f64, f64); 4] {
    let (n, c) = s.a.sin_cos();
    let (p, q) = (0.5 * (c - n), 0.5 * (c + n));
    [(p, q), (-q, p), (-p, -q), (q, -p)]
}

/// Linearised constraint "corner of b stays outside the face of a", for the two closest corners.
fn face(rows: &mut Rows, a: &Sq, b: &Sq, va: usize, vb: usize, quarter: usize, d: f64, t: usize, ride: (usize, f64)) {
    let (n, c) = a.a.sin_cos();
    let u = [(c, n), (-n, c), (-c, -n), (n, -c)][quarter];
    let mut cs: Vec<(f64, (f64, f64))> = corners(b)
        .iter()
        .map(|&q| (u.0 * (b.x - a.x + q.0) + u.1 * (b.y - a.y + q.1) - 0.5, q))
        .collect();
    cs.sort_by(|x, y| x.0.total_cmp(&y.0));
    for &(g, q) in cs.iter().take(2) {
        if g > 4.8 * d {
            continue;
        }
        let r = (b.x - a.x + q.0, b.y - a.y + q.1);
        let ta = -u.1 * r.0 + u.0 * r.1; // d(u)/d(angle of a) . r
        let tb = u.0 * -q.1 + u.1 * q.0;
        let at = |v: usize, k: usize| if v == NONE { NONE } else { 3 * v + k };
        rows.add(
            g / d,
            &[(at(va, 0), -u.0), (at(va, 1), -u.1), (at(va, 2), ta), (at(vb, 0), u.0), (at(vb, 1), u.1), (at(vb, 2), tb), (t, 1.0), (ride.0, ride.1 * (u.0 + u.1))],
        );
    }
}

fn best_face(p: &Sq, q: &Sq) -> (bool, usize) {
    let (dx, dy) = (q.x - p.x, q.y - p.y);
    let mut best = (f64::MIN, false, 0);
    for (own, s, sign) in [(false, p, 1.0), (true, q, -1.0)] {
        let (n, c) = s.a.sin_cos();
        let (u, v) = (sign * (dx * c + dy * n), sign * (dy * c - dx * n));
        for (k, val) in [(0, u), (1, v), (2, -u), (3, -v)] {
            if val > best.0 + 1e-12 {
                best = (val, own, k);
            }
        }
    }
    (best.1, best.2)
}

/// What a square may do in a step.
pub const FREE: u8 = 0;
/// Part of the lattice anchored at the lower left.
pub const FIXED: u8 = 1;
/// Part of the lattice anchored at the upper right, which moves by (df, df).
pub const RIDES: u8 = 2;

/// One LP step of trust radius `d`; with `free_f` the side may change. Returns the moved packing.
pub fn step(p: &Pack, role: Option<&[u8]>, free_f: bool, d: f64) -> Option<Pack> {
    let is = |i: usize| role.map_or(FREE, |r| r[i]);
    let mut var = vec![NONE; p.sq.len()];
    let mut m = 0;
    for i in 0..p.sq.len() {
        if is(i) == FREE {
            var[i] = m;
            m += 1;
        }
    }
    let vf = if free_f { 3 * m } else { NONE };
    let t = 3 * m + free_f as usize;
    let nv = t + 1;
    let mut rows = Rows { i: vec![], j: vec![], v: vec![], b: vec![] };
    for (i, j) in near_pairs(&p.sq, 1.4143 + 3.0 * d) {
        if var[i] == NONE && var[j] == NONE {
            continue;
        }
        let (a, b) = (&p.sq[i], &p.sq[j]);
        if gap(a, b) > 4.8 * d {
            continue;
        }
        let ride = |v: usize| if free_f && is(v) == RIDES { 1.0 } else { 0.0 };
        match best_face(a, b) {
            (false, k) => face(&mut rows, a, b, var[i], var[j], k, d, t, (vf, ride(j) - ride(i))),
            (true, k) => face(&mut rows, b, a, var[j], var[i], k, d, t, (vf, ride(i) - ride(j))),
        }
    }
    let (w, h) = (p.w + p.f, p.h + p.f);
    for (i, s) in p.sq.iter().enumerate() {
        let v = var[i];
        if v == NONE {
            continue;
        }
        let e = half(s.a);
        if s.x.min(s.y).min(w - s.x).min(h - s.y) - e < 3.0 * d {
            for q in corners(s) {
                let (dx, dy) = (-q.1, q.0); // motion of the corner per unit of angle
                let (px, py) = (s.x + q.0, s.y + q.1);
                for (g, tx, ty, ta, tf) in
                    [(px, 1.0, 0.0, dx, 0.0), (py, 0.0, 1.0, dy, 0.0), (w - px, -1.0, 0.0, -dx, 1.0), (h - py, 0.0, -1.0, -dy, 1.0)]
                {
                    if g < 3.0 * d {
                        rows.add(g / d, &[(3 * v, tx), (3 * v + 1, ty), (3 * v + 2, ta), (vf, tf), (t, 1.0)]);
                    }
                }
            }
        }
        for (on, cx, cy, fx, fy) in [(p.keep.0, 0.0, p.h, 0.0, 1.0), (p.keep.1, p.w, 0.0, 1.0, 0.0)] {
            if on {
                kept_cell(&mut rows, p, s, v, vf, t, d, (cx, cy, fx, fy));
            }
        }
    }
    for c in 0..nv {
        // -1 <= z <= 1, and t >= 0
        for sg in [1.0, -1.0] {
            let r = rows.b.len();
            rows.i.push(r);
            rows.j.push(c);
            rows.v.push(sg);
            rows.b.push(if c == t { if sg < 0.0 { 0.0 } else { 1e4 } } else { 1.0 });
        }
    }
    let mut q = vec![0.0; nv];
    q[t] = if free_f { 60.0 } else { 1.0 };
    if free_f {
        q[vf] = 1.0;
    }
    let nr = rows.b.len();
    let a = CscMatrix::new_from_triplets(nr, nv, rows.i, rows.j, rows.v);
    // A light proximal term keeps loose squares from wandering, which costs second-order overlap.
    let prox = CscMatrix::new(nv, nv, (0..=nv).collect(), (0..nv).collect(), vec![2e-3; nv]);
    let settings = DefaultSettingsBuilder::default().verbose(false).max_iter(60).tol_feas(1e-9).tol_gap_abs(1e-9).tol_gap_rel(1e-9).build().ok()?;
    let mut s = DefaultSolver::new(&prox, &q, &a, &rows.b, &[SupportedConeT::NonnegativeConeT(nr)], settings).ok()?;
    s.solve();
    if !matches!(s.solution.status, SolverStatus::Solved | SolverStatus::AlmostSolved) {
        return None;
    }
    let z = &s.solution.x;
    let mut out = p.clone();
    for (i, s) in out.sq.iter_mut().enumerate() {
        if var[i] != NONE {
            let v = 3 * var[i];
            s.x += d * z[v];
            s.y += d * z[v + 1];
            s.a = fold(s.a + d * z[v + 2]);
        } else if free_f && is(i) == RIDES {
            s.x += d * z[vf];
            s.y += d * z[vf];
        }
    }
    if free_f {
        out.f += d * z[vf];
    }
    Some(out)
}

/// The f x f cell whose lower-left corner is (cx, cy) must stay empty; it grows with f.
/// (fx, fy) says which coordinates are measured from a corner that itself does not move with f.
fn kept_cell(rows: &mut Rows, p: &Pack, s: &Sq, v: usize, vf: usize, t: usize, d: f64, cell: (f64, f64, f64, f64)) {
    let (cx, cy, _, _) = cell;
    let f = p.f;
    let pts = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)];
    // Candidate faces: four of the cell, four of the square.
    let mut best = (f64::MIN, 0);
    let (n, c) = s.a.sin_cos();
    let e = half(s.a);
    let us = [(c, n), (-n, c), (-c, -n), (n, -c)];
    let cellg = [s.x - e - cx - f, s.y - e - cy - f, cx - s.x - e, cy - s.y - e];
    for (k, g) in cellg.iter().enumerate() {
        if *g > best.0 {
            best = (*g, k);
        }
    }
    for (k, u) in us.iter().enumerate() {
        let g = pts.iter().map(|q| u.0 * (cx + q.0 * f - s.x) + u.1 * (cy + q.1 * f - s.y) - 0.5).fold(f64::MAX, f64::min);
        if g > best.0 {
            best = (g, 4 + k);
        }
    }
    if best.0 > 5.0 * d {
        return;
    }
    if best.1 < 4 {
        for q in corners(s) {
            let (px, py, dx, dy) = (s.x + q.0, s.y + q.1, -q.1, q.0);
            let (g, tx, ty, ta, tf) = [
                (px - cx - f, 1.0, 0.0, dx, -1.0),
                (py - cy - f, 0.0, 1.0, dy, -1.0),
                (cx - px, -1.0, 0.0, -dx, 0.0),
                (cy - py, 0.0, -1.0, -dy, 0.0),
            ][best.1];
            if g < 5.0 * d {
                rows.add(g / d, &[(3 * v, tx), (3 * v + 1, ty), (3 * v + 2, ta), (vf, tf), (t, 1.0)]);
            }
        }
    } else {
        let u = us[best.1 - 4];
        for q in pts {
            let r = (cx + q.0 * f - s.x, cy + q.1 * f - s.y);
            let g = u.0 * r.0 + u.1 * r.1 - 0.5;
            if g < 5.0 * d {
                let ta = -u.1 * r.0 + u.0 * r.1;
                rows.add(g / d, &[(3 * v, -u.0), (3 * v + 1, -u.1), (3 * v + 2, ta), (vf, u.0 * q.0 + u.1 * q.1), (t, 1.0)]);
            }
        }
    }
}

pub struct Opts {
    pub start: f64,
    pub stop: f64,
    pub max_steps: usize,
    /// Give up when the side is still above this after a few steps with no sign of getting there.
    pub target: f64,
}

/// Minimise the side from any start, feasible or not. The result is not hardened.
pub fn quench(p: &Pack, o: &Opts) -> Pack {
    quench_roles(p, None, o)
}

pub fn quench_roles(p: &Pack, role: Option<&[u8]>, o: &Opts) -> Pack {
    let merit = |p: &Pack| p.f + 25.0 * (-p.min_gap()).max(0.0);
    let mut cur = p.clone();
    let mut m = merit(&cur);
    let mut d = o.start;
    let mut hist = vec![m];
    for it in 0..o.max_steps {
        let Some(nx) = step(&cur, role, true, d) else {
            d *= 0.3;
            if d < o.stop {
                break;
            }
            continue;
        };
        let nm = merit(&nx);
        let gain = m - nm;
        let nx_ok = nm - nx.f < 0.5 * (m - cur.f) + 0.1 * d;
        if gain > 0.0 {
            cur = nx;
            m = nm;
            if gain > 0.5 * d && nx_ok {
                d = (d * 1.6).min(0.15);
            } else if gain < 0.05 * d {
                d *= 0.35;
            }
        } else {
            d *= 0.25;
        }
        hist.push(m);
        if d < o.stop {
            break;
        }
        // Rate test: extrapolate the last four steps.
        if it >= 6 && m > o.target {
            let drop = hist[hist.len() - 5] - m;
            if m - 4.0 * drop > o.target {
                break;
            }
        }
    }
    cur
}

/// Remove overlaps around a changed cluster at a fixed side. Only `mob` moves.
pub fn repair(p: &Pack, mob: &[bool], steps: usize) -> Option<Pack> {
    let role: Vec<u8> = mob.iter().map(|&m| if m { FREE } else { FIXED }).collect();
    let viol = |p: &Pack| -p.min_gap();
    let mut cur = p.clone();
    let mut v = viol(&cur);
    let mut d = 0.12;
    for it in 0..steps {
        if v < 1e-7 {
            return Some(cur);
        }
        match step(&cur, Some(&role), false, d) {
            Some(nx) => {
                let nv = viol(&nx);
                if nv < v {
                    if it > 5 && nv > 0.8 * v {
                        return None;
                    }
                    cur = nx;
                    v = nv;
                    d = (d * 1.2).min(0.2);
                } else {
                    d *= 0.35;
                }
            }
            None => d *= 0.35,
        }
        if d < 1e-4 {
            return None;
        }
    }
    (v < 1e-7).then_some(cur)
}

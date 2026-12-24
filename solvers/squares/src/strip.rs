//! Parametric constructor for the known tilted-strip families (Erdos-Graham, Goebel, Cantrell, Ellsworth):
//! parallel rows of squares at one angle cross the box, each row slides freely, and two staircases of
//! upright squares fill the corners the rows leave. For one angle and one row phase the best staircase is
//! found exactly by dynamic programming, so scanning (side, angle, phase) covers the whole family.
use crate::geom::{Pack, Sq};

pub struct Shape {
    pub w: usize,
    pub h: usize,
    pub f: f64,
    pub keep: (bool, bool),
}

struct Side {
    count: Vec<i32>, // J_k: columns of the staircase that cut row k
    height: Vec<i32>,
}

/// Best staircase in the bottom-right corner for rows with lower lines y = c[k] + x tan(th).
/// `left[k]` is the smallest x of the row's lower-left corner, `right[k]` the largest x of its lower-right one.
fn stair(c: &[f64], left: &[f64], right: &[f64], wide: f64, cols: usize, cap: &[i32], th: f64, tol: f64, bias: i32) -> (i32, Side) {
    let (cos, tan) = (th.cos(), th.tan());
    let r = c.len();
    let cnt = |k: usize, j: usize| -> i32 {
        let x = if j == 0 { right[k] } else { right[k].min(wide - j as f64) };
        ((x - left[k]) / cos + tol).floor().max(0.0) as i32
    };
    let col = |j: usize, m: usize| -> i32 {
        if m >= r {
            return cap[j];
        }
        ((c[m] + (wide - j as f64 - 1.0) * tan + tol * 0.5).floor().max(0.0) as i32).min(cap[j])
    };
    let neg = i32::MIN / 2;
    let mut v = vec![neg; r + 1];
    v[r] = 0;
    let mut from: Vec<Vec<usize>> = Vec::with_capacity(cols + 1);
    for j in 0..=cols {
        let mut run = neg;
        let mut arg = r;
        let mut nv = vec![neg; r + 1];
        let mut fr = vec![0; r + 1];
        for m in (0..=r).rev() {
            if m < r {
                run += cnt(m, j) * (1000 + bias);
            }
            if v[m] > run {
                run = v[m];
                arg = m;
            }
            nv[m] = run + if j < cols { 1000 * col(j, m) } else { 0 };
            fr[m] = arg;
        }
        v = nv;
        from.push(fr);
    }
    // Every row is decided after the last column, so the answer sits at m = 0.
    let mut side = Side { count: vec![0; r], height: vec![0; cols] };
    let mut m = 0;
    for j in (0..=cols).rev() {
        if j < cols {
            side.height[j] = col(j, m);
        }
        let prev = from[j][m];
        for k in m..prev {
            side.count[k] = j as i32;
        }
        m = prev;
    }
    let tilted = (0..r).map(|k| cnt(k, side.count[k] as usize)).sum::<i32>();
    (tilted + side.height.iter().sum::<i32>(), side)
}

/// Down-set of upright squares in the bottom-left corner: column i holds b[i] of them.
type Corner = Vec<i32>;

fn corner_left(c: f64, b: &Corner, th: f64) -> f64 {
    let (s, co) = th.sin_cos();
    let mut x = 0.0f64;
    for (i, &n) in b.iter().enumerate() {
        let (right, top) = (i as f64 + 1.0, n as f64);
        if n > 0 && c < top {
            x = x.max((right + s).min((top - c) * co / s).min(co * (right * co + (top - c) * s)));
        }
    }
    x
}

/// Squares that corner blocks add, given the rows' limits. Tries triangles and single rows, then grows greedily.
fn best_corner(c: &[f64], left: &[f64], right: &[f64], wmax: usize, hmax: usize, th: f64, tol: f64) -> (i32, Corner) {
    let cos = th.cos();
    let top = c.partition_point(|&y| y < hmax as f64);
    let cnt = |l: f64, k: usize| ((right[k] - l) / cos + tol).floor().max(0.0) as i32;
    let base: Vec<i32> = (0..top).map(|k| cnt(left[k], k)).collect();
    let value = |b: &Corner| -> i32 {
        let hi = b.first().copied().unwrap_or(0) as f64;
        let mut v = b.iter().sum::<i32>();
        for k in 0..top {
            if c[k] >= hi {
                break;
            }
            if base[k] > 0 {
                v -= base[k] - cnt(left[k].max(corner_left(c[k], b, th)), k);
            }
        }
        v
    };
    let mut best = (0, vec![]);
    let room = wmax.min(hmax) as i32;
    for m in 1..=room {
        let b: Corner = (0..m).map(|i| m - i).collect();
        let v = value(&b);
        // Ties go to the block: the row slack it uses up may let the opposite corner gain a square.
        if v >= best.0 {
            best = (v, b);
        } else if v < best.0 - 3 {
            break;
        }
    }
    loop {
        let mut go = false;
        for i in 0..=best.1.len().min(wmax - 1) {
            let mut b = best.1.clone();
            if i == b.len() {
                b.push(0);
            }
            if (i > 0 && b[i - 1] <= b[i]) || b[i] as usize >= hmax {
                continue;
            }
            b[i] += 1;
            let v = value(&b);
            if v > best.0 {
                best = (v, b);
                go = true;
            }
        }
        if !go {
            return best;
        }
    }
}

/// Lower bound for x of a row's lower-left corner from the left wall, the floor and a kept f x f cell.
fn wall_left(c: f64, f: f64, keep: bool, th: f64) -> f64 {
    let (s, co) = th.sin_cos();
    let mut x = s.max(-c / th.tan());
    if keep && c < f {
        // Clear the cell with the row's upper-left corner or with its short side.
        let face = {
            let along = f * (s + co); // farthest corner of the cell along the row
            (along - c * s) * co
        };
        x = x.max((f + s).min(face).min((f - c) * co / s));
    }
    x
}

/// Row phases worth trying: rows can slide down until one rests on a staircase corner, or sit symmetrically.
pub fn phases(sh: &Shape, th: f64) -> Vec<f64> {
    let (wide, tall) = (sh.w as f64 + sh.f, sh.h as f64 + sh.f);
    let (tan, sec) = (th.tan(), 1.0 / th.cos());
    let mid = 0.5 * (tall - wide * tan);
    let mut v: Vec<f64> = (0..sh.w).map(|j| -(wide - j as f64 - 1.0) * tan).chain([mid, mid - 0.5 * sec]).collect();
    v.extend((1..=2).map(|i| i as f64 - wide * tan));
    let mut v: Vec<f64> = v.iter().map(|x| x.rem_euclid(sec)).collect();
    v.sort_by(f64::total_cmp);
    v.dedup_by(|a, b| (*a - *b).abs() < 0.02);
    v
}

/// Squares of the best strip packing for this angle and phase, and how many there are. `tol` lets rows be
/// that much too short (in squares), which gives slightly overlapping starts for the optimizer.
pub fn build(sh: &Shape, th: f64, phase: f64, tol: f64, want: bool) -> (i32, Option<Pack>) {
    // The staircase program does not see the corner blocks, so also try it with a preference for tilted squares.
    let a = build_with(sh, th, phase, tol, 1, want);
    let b = build_with(sh, th, phase, tol, 90, want);
    if b.0 > a.0 { b } else { a }
}

fn build_with(sh: &Shape, th: f64, phase: f64, tol: f64, bias: i32, want: bool) -> (i32, Option<Pack>) {
    let (wide, tall) = (sh.w as f64 + sh.f, sh.h as f64 + sh.f);
    let (sin, cos) = th.sin_cos();
    let (tan, sec) = (sin / cos, 1.0 / cos);
    let k0 = ((-sec - wide * tan) / sec).floor() as i32;
    let mut c = vec![];
    let mut k = k0;
    loop {
        let y = phase + k as f64 * sec;
        if y >= tall {
            break;
        }
        if y + wide * tan > 0.0 {
            c.push(y);
        }
        k += 1;
    }
    let r = c.len();
    let turn: Vec<f64> = c.iter().rev().map(|y| tall - y - sec - wide * tan).collect();
    // Without mirroring, the kept cells are the bottom-left and top-right ones.
    let mut base_l: Vec<f64> = c.iter().map(|&y| wall_left(y, sh.f, sh.keep.1, th)).collect();
    let mut base_t: Vec<f64> = turn.iter().map(|&y| wall_left(y, sh.f, sh.keep.0, th)).collect();
    let mut left = base_l.clone();
    let mut tcols: Side = Side { count: vec![0; r], height: vec![0; sh.w] };
    let mut best = -1;
    let mut out: Option<(Side, Side, Vec<f64>, Vec<f64>, Corner, Corner)> = None;
    let (mut cl, mut ct): (Corner, Corner) = (vec![], vec![]);
    let mut cornered = false;
    for _ in 0..8 {
        let right: Vec<f64> = (0..r).map(|k| wide + sin - base_t[r - 1 - k]).collect();
        // Columns of the two staircases share a stack; columns are offset by f, so two may overlap one.
        let cap = |other: &Side, below: &Corner, above: &Corner| -> Vec<i32> {
            (0..sh.w)
                .map(|j| {
                    let i = sh.w - 1 - j;
                    let a = other.height[i];
                    let b = if i + 1 < sh.w && sh.f > 0.0 { other.height[i + 1] } else { 0 };
                    if below.get(i).copied().unwrap_or(0) > 0 {
                        return 0;
                    }
                    // With the bias on, neither staircase may cross the middle line of the box.
                    let line = 0.5 * tall + (0.5 * wide - j as f64 - 1.0) * tan;
                    let most = if bias > 1 { (line.floor() as i32).clamp(0, sh.h as i32) } else { sh.h as i32 };
                    most.min(sh.h as i32 - a.max(b).max(above.get(j).copied().unwrap_or(0)))
                })
                .collect()
        };
        let (_, bs) = stair(&c, &left, &right, wide, sh.w, &cap(&tcols, &cl, &ct), th, tol, bias);
        let mut left_t = base_t.clone();
        for k in 0..r {
            if bs.count[k] > 0 {
                // Turned by 180 degrees the row's limit x_lr <= wide - J becomes x_ll >= J + sin.
                left_t[r - 1 - k] = left_t[r - 1 - k].max(bs.count[k] as f64 + sin);
            }
        }
        let right_t: Vec<f64> = (0..r).map(|k| wide + sin - base_l[r - 1 - k]).collect();
        let (tot, ts) = stair(&turn, &left_t, &right_t, wide, sh.w, &cap(&bs, &ct, &cl), th, tol, bias);
        let total = tot + bs.height.iter().sum::<i32>() + cl.iter().sum::<i32>() + ct.iter().sum::<i32>();
        left = base_l.clone();
        for k in 0..r {
            if ts.count[r - 1 - k] > 0 {
                left[k] = left[k].max(ts.count[r - 1 - k] as f64 + sin);
            }
        }
        tcols = Side { count: ts.count.clone(), height: ts.height.clone() };
        let better = total > best;
        // Room for corner blocks between the two staircases.
        let free = |s: &Side| s.height.iter().rev().take_while(|&&h| h == 0).count();
        let (fl, ft) = (free(&bs), free(&ts));
        let tall_free = sh.h - (ts.height[0] as usize).max(bs.height[0] as usize).min(sh.h);
        if better {
            best = total;
            out = Some((bs, ts, base_l.clone(), base_t.clone(), cl.clone(), ct.clone()));
        } else if cornered {
            break;
        }
        if !better || cornered {
            if cornered {
                continue;
            }
            cornered = true;
            let (bs, ts, ..) = out.as_ref().unwrap();
            let lim_l = |k: usize| base_l[k].max(if ts.count[r - 1 - k] > 0 { ts.count[r - 1 - k] as f64 + sin } else { 0.0 });
            let lim_t = |k: usize| base_t[k].max(if bs.count[r - 1 - k] > 0 { bs.count[r - 1 - k] as f64 + sin } else { 0.0 });
            let ll: Vec<f64> = (0..r).map(lim_l).collect();
            let lt: Vec<f64> = (0..r).map(lim_t).collect();
            if !sh.keep.1 && fl > 0 && tall_free > 0 {
                let right: Vec<f64> = (0..r).map(|k| wide + sin - lt[r - 1 - k]).collect();
                cl = best_corner(&c, &ll, &right, fl, tall_free, th, tol).1;
            }
            let ll: Vec<f64> = (0..r).map(|k| ll[k].max(corner_left(c[k], &cl, th))).collect();
            if !sh.keep.0 && ft > 0 && tall_free > 0 && cl.first().map_or(true, |&b| (b as usize) < sh.h) {
                let right: Vec<f64> = (0..r).map(|k| wide + sin - ll[r - 1 - k]).collect();
                let below = cl.first().copied().unwrap_or(0) as usize;
                let high = if ft + cl.len() > sh.w { tall_free.min(sh.h - below) } else { tall_free };
                ct = best_corner(&turn, &lt, &right, ft, high, th, tol).1;
            }
            if cl.is_empty() && ct.is_empty() {
                break;
            }
            for k in 0..r {
                base_l[k] = base_l[k].max(corner_left(c[k], &cl, th));
                base_t[k] = base_t[k].max(corner_left(turn[k], &ct, th));
            }
            left = (0..r).map(|k| base_l[k].max(if ts.count[r - 1 - k] > 0 { ts.count[r - 1 - k] as f64 + sin } else { 0.0 })).collect();
            tcols = Side { count: ts.count.clone(), height: ts.height.clone() };
        }
    }
    if !want {
        return (best, None);
    }
    let (bs, ts, base_l, base_t, cl, ct) = out.unwrap();
    let mut sq = Vec::with_capacity(best as usize);
    for k in 0..r {
        let mut l = base_l[k];
        if ts.count[r - 1 - k] > 0 {
            l = l.max(ts.count[r - 1 - k] as f64 + sin);
        }
        let mut x = wide + sin - base_t[r - 1 - k];
        if bs.count[k] > 0 {
            x = x.min(wide - bs.count[k] as f64);
        }
        let len = (x - l) / cos;
        let b = (len + tol).floor().max(0.0) as i32;
        let step = if b > 0 { len / b as f64 } else { 0.0 };
        for i in 0..b {
            let u = (i as f64 + 0.5) * step;
            let (px, py) = (l + u * cos, c[k] + l * tan + u * sin);
            sq.push(Sq { x: px - 0.5 * sin, y: py + 0.5 * cos, a: th });
        }
    }
    for j in 0..sh.w {
        for i in 0..bs.height[j] {
            sq.push(Sq { x: wide - j as f64 - 0.5, y: i as f64 + 0.5, a: 0.0 });
        }
        for i in 0..ts.height[j] {
            sq.push(Sq { x: j as f64 + 0.5, y: tall - i as f64 - 0.5, a: 0.0 });
        }
    }
    for (i, &n) in cl.iter().enumerate() {
        sq.extend((0..n).map(|m| Sq { x: i as f64 + 0.5, y: m as f64 + 0.5, a: 0.0 }));
    }
    for (i, &n) in ct.iter().enumerate() {
        sq.extend((0..n).map(|m| Sq { x: wide - i as f64 - 0.5, y: tall - m as f64 - 0.5, a: 0.0 }));
    }
    // Mirror, so that the staircases sit bottom-left and top-right as `compose` expects.
    for s in &mut sq {
        s.x = wide - s.x;
        s.a = crate::geom::fold(-s.a);
    }
    (best, Some(Pack { w: sh.w as f64, h: sh.h as f64, f: sh.f, keep: sh.keep, sq }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::FRAC_PI_4;

    #[test]
    fn known_diagonal_packings() {
        // (box, extra squares, fraction): Goebel's 5, 10, 27 and 65.
        for (w, extra, f) in [(2, 1, 0.70711), (3, 1, 0.70711), (5, 2, 0.70711), (8, 1, 0.53554)] {
            let sh = Shape { w, h: w, f, keep: (false, false) };
            let best = phases(&sh, FRAC_PI_4).iter().map(|&p| build(&sh, FRAC_PI_4, p, 1e-4, false).0).max().unwrap();
            assert!(best >= (w * w + extra) as i32, "{w}: {best}");
        }
    }

    #[test]
    fn exact_starts_do_not_overlap() {
        for (w, h, f) in [(4, 4, 0.9), (6, 14, 0.75), (8, 20, 0.72), (12, 12, 0.6)] {
            for keep in [(false, false), (true, false), (true, true)] {
                let sh = Shape { w, h, f, keep };
                for i in 0..40 {
                    let th = 0.15 + 0.03 * i as f64;
                    for ph in phases(&sh, th) {
                        let (n, p) = build(&sh, th, ph, 0.0, true);
                        let p = p.unwrap();
                        assert_eq!(n as usize, p.sq.len());
                        assert!(p.min_gap() > -1e-9, "{w}x{h} {keep:?} th {th} ph {ph}: {}", p.min_gap());
                    }
                }
            }
        }
    }
}

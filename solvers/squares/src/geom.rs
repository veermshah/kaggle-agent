//! Unit squares, boxes and separations in plain f64. The certified checks live in `verify`.
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sq {
    pub x: f64,
    pub y: f64,
    pub a: f64,
}

/// Angle folded into (-pi/4, pi/4]; a unit square looks the same after a quarter turn.
pub fn fold(a: f64) -> f64 {
    let r = a - (a / FRAC_PI_2).round() * FRAC_PI_2;
    if r <= -FRAC_PI_4 { r + FRAC_PI_2 } else { r }
}

/// Half the width (and height) of the bounding box of a unit square at angle `a`.
pub fn half(a: f64) -> f64 {
    0.5 * (a.cos().abs() + a.sin().abs())
}

/// Largest separation over the four face normals: >= 0 means the interiors are disjoint.
pub fn gap(p: &Sq, q: &Sq) -> f64 {
    let (dx, dy) = (q.x - p.x, q.y - p.y);
    let r = 0.5 + half(p.a - q.a);
    let (pc, ps) = (p.a.cos(), p.a.sin());
    let (qc, qs) = (q.a.cos(), q.a.sin());
    let m = (dx * pc + dy * ps).abs().max((dy * pc - dx * ps).abs());
    m.max((dx * qc + dy * qs).abs()).max((dy * qc - dx * qs).abs()) - r
}

/// `sq` inside the box [0, w+f] x [0, h+f]. With `keep.0` the f x f cell in the top-left corner stays
/// empty, with `keep.1` the one in the bottom-right corner (see `compose` for why that matters).
#[derive(Clone, Debug)]
pub struct Pack {
    pub w: f64,
    pub h: f64,
    pub f: f64,
    pub keep: (bool, bool),
    pub sq: Vec<Sq>,
}

/// Index pairs whose centres are closer than `r`, found with a uniform grid.
pub fn near_pairs(sq: &[Sq], r: f64) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(sq.len() * 4);
    if sq.is_empty() {
        return out;
    }
    let x0 = sq.iter().map(|s| s.x).fold(f64::MAX, f64::min);
    let y0 = sq.iter().map(|s| s.y).fold(f64::MAX, f64::min);
    let x1 = sq.iter().map(|s| s.x).fold(f64::MIN, f64::max);
    let nx = ((x1 - x0) / r) as usize + 1;
    let y1 = sq.iter().map(|s| s.y).fold(f64::MIN, f64::max);
    let ny = ((y1 - y0) / r) as usize + 1;
    if nx * ny > 16 * sq.len() + 64 {
        // Far-flung input (only possible in files): no grid, just compare all.
        for i in 0..sq.len() {
            for j in 0..i {
                let (dx, dy) = (sq[i].x - sq[j].x, sq[i].y - sq[j].y);
                if dx * dx + dy * dy < r * r {
                    out.push((j, i));
                }
            }
        }
        return out;
    }
    // Linked lists per cell: `head` of the cell, `next` of each square.
    const END: u32 = u32::MAX;
    let mut head = vec![END; nx * ny];
    let mut next = vec![END; sq.len()];
    for (i, s) in sq.iter().enumerate() {
        let (cx, cy) = (((s.x - x0) / r) as usize, ((s.y - y0) / r) as usize);
        for gy in cy.saturating_sub(1)..=(cy + 1).min(ny - 1) {
            for gx in cx.saturating_sub(1)..=(cx + 1).min(nx - 1) {
                let mut j = head[gy * nx + gx];
                while j != END {
                    let q = &sq[j as usize];
                    let (dx, dy) = (s.x - q.x, s.y - q.y);
                    if dx * dx + dy * dy < r * r {
                        out.push((j as usize, i));
                    }
                    j = next[j as usize];
                }
            }
        }
        next[i] = head[cy * nx + cx];
        head[cy * nx + cx] = i as u32;
    }
    out
}

/// Separation of a square from an axis-aligned box given by its centre and half sides.
pub fn box_gap(s: &Sq, cx: f64, cy: f64, hx: f64, hy: f64) -> f64 {
    let (dx, dy) = (s.x - cx, s.y - cy);
    let (c, n) = (s.a.cos(), s.a.sin());
    let e = half(s.a);
    let ax = (dx.abs() - hx - e).max(dy.abs() - hy - e);
    let r1 = hx * c.abs() + hy * n.abs() + 0.5;
    let r2 = hx * n.abs() + hy * c.abs() + 0.5;
    ax.max((dx * c + dy * n).abs() - r1).max((dy * c - dx * n).abs() - r2)
}

impl Pack {
    /// Most negative separation (walls, pairs, kept corners); >= 0 means feasible.
    pub fn min_gap(&self) -> f64 {
        let mut m = f64::MAX;
        for s in &self.sq {
            m = m.min(self.wall_gap(s));
        }
        for (i, j) in near_pairs(&self.sq, 1.4143) {
            m = m.min(gap(&self.sq[i], &self.sq[j]));
        }
        m
    }

    pub fn wall_gap(&self, s: &Sq) -> f64 {
        let e = half(s.a);
        let mut m = (s.x - e).min(s.y - e).min(self.w + self.f - s.x - e).min(self.h + self.f - s.y - e);
        let r = 0.5 * self.f;
        if self.keep.0 {
            m = m.min(box_gap(s, r, self.h + r, r, r));
        }
        if self.keep.1 {
            m = m.min(box_gap(s, self.w + r, r, r, r));
        }
        m
    }

    /// Spread the centres just enough to remove small overlaps, then measure `f` again.
    pub fn harden(&mut self) {
        for _ in 0..4 {
            let g = self.min_gap_pairs();
            if g >= 0.0 {
                break;
            }
            let t = 1.0 + 1.5 * -g + 1e-15;
            for s in &mut self.sq {
                s.x *= t;
                s.y *= t;
            }
        }
        self.fit();
        if self.keep.0 || self.keep.1 {
            // Wall and kept-corner violations are cured by a slightly larger f.
            for _ in 0..40 {
                let g = self.sq.iter().map(|s| self.wall_gap(s)).fold(f64::MAX, f64::min);
                if g >= -1e-15 {
                    break;
                }
                // Larger f means larger kept cells too, so spread again.
                let t = 1.0 - 2.0 * g;
                for s in &mut self.sq {
                    s.x *= t;
                    s.y *= t;
                }
                self.fit();
            }
        }
    }

    pub fn min_gap_pairs(&self) -> f64 {
        near_pairs(&self.sq, 1.4143).iter().map(|&(i, j)| gap(&self.sq[i], &self.sq[j])).fold(f64::MAX, f64::min)
    }

    /// Move the packing against the left and bottom walls and set `f` to what it needs.
    pub fn fit(&mut self) {
        let lo = |v: fn(&Sq) -> f64, p: &Self| p.sq.iter().map(|s| v(s) - half(s.a)).fold(f64::MAX, f64::min);
        let (x0, y0) = (lo(|s| s.x, self), lo(|s| s.y, self));
        for s in &mut self.sq {
            s.x -= x0;
            s.y -= y0;
        }
        let x1 = self.sq.iter().map(|s| s.x + half(s.a)).fold(0.0, f64::max);
        let y1 = self.sq.iter().map(|s| s.y + half(s.a)).fold(0.0, f64::max);
        self.f = (x1 - self.w).max(y1 - self.h).max(0.0);
    }

    pub fn transpose(&self) -> Pack {
        let sq = self.sq.iter().map(|s| Sq { x: s.y, y: s.x, a: -s.a }).collect();
        Pack { w: self.h, h: self.w, f: self.f, keep: (self.keep.1, self.keep.0), sq }
    }

    /// Half turn, which swaps the two kept corners.
    pub fn rotate(&self) -> Pack {
        let (w, h) = (self.w + self.f, self.h + self.f);
        let sq = self.sq.iter().map(|s| Sq { x: w - s.x, y: h - s.y, a: s.a }).collect();
        Pack { keep: (self.keep.1, self.keep.0), sq, ..*self }
    }
}

/// Small, fast, seedable generator (xoshiro-style splitmix), so runs repeat without a dependency.
#[derive(Clone)]
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn f(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
    /// Roughly normal, mean 0 and standard deviation 1.
    pub fn gauss(&mut self) -> f64 {
        let u = self.f().max(1e-300);
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * self.f()).cos()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn near_pairs_finds_every_pair() {
        let mut rng = Rng(9);
        for spread in [3.0, 12.0, 900.0] {
            let sq: Vec<Sq> = (0..80).map(|_| Sq { x: spread * rng.f() - 1.0, y: spread * rng.f(), a: 0.0 }).collect();
            let mut got = near_pairs(&sq, 1.4142);
            got.sort();
            let mut want = vec![];
            for i in 0..80 {
                for j in i + 1..80 {
                    if (sq[i].x - sq[j].x).powi(2) + (sq[i].y - sq[j].y).powi(2) < 1.4142 * 1.4142 {
                        want.push((i, j));
                    }
                }
            }
            assert_eq!(got, want);
        }
    }
}

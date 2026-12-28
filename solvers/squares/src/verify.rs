//! The metric's feasibility test, decided in double-double arithmetic (about 31 digits).
//!
//! Kaggle's metric accepts a pair of squares only if interval arithmetic proves that some face normal
//! separates them. The same question is answered here from the submitted decimal text with a rigorous error
//! allowance: a pair passes if its separation exceeds `ERR`, or if it is exactly zero because both squares
//! are upright and their coordinates are short binary fractions. Anything closer is rejected, which is
//! stricter than the metric (it climbs to 500 digits) and never laxer.
use std::ops::{Add, Mul, Neg, Sub};

const ERR: f64 = 1e-26;

#[derive(Clone, Copy, Debug)]
pub struct Dd(pub f64, pub f64);

fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    (s, (a - (s - v)) + (b - v))
}

fn quick(a: f64, b: f64) -> Dd {
    let s = a + b;
    Dd(s, b - (s - a))
}

impl Add for Dd {
    type Output = Dd;
    fn add(self, o: Dd) -> Dd {
        let (s, e) = two_sum(self.0, o.0);
        let (t, g) = two_sum(self.1, o.1);
        let r = quick(s, e + t);
        quick(r.0, r.1 + g)
    }
}
impl Neg for Dd {
    type Output = Dd;
    fn neg(self) -> Dd {
        Dd(-self.0, -self.1)
    }
}
impl Sub for Dd {
    type Output = Dd;
    fn sub(self, o: Dd) -> Dd {
        self + -o
    }
}
impl Mul for Dd {
    type Output = Dd;
    fn mul(self, o: Dd) -> Dd {
        let p = self.0 * o.0;
        let e = self.0.mul_add(o.0, -p);
        quick(p, e + (self.0 * o.1 + self.1 * o.0))
    }
}

impl Dd {
    pub fn div_f(self, b: f64) -> Dd {
        let q1 = self.0 / b;
        let r = self - Dd(q1, 0.0) * Dd(b, 0.0);
        let q2 = r.0 / b;
        let r = r - Dd(q2, 0.0) * Dd(b, 0.0);
        quick(q1, q2) + Dd(r.0 / b, 0.0)
    }
    fn div(self, b: Dd) -> Dd {
        let q1 = self.0 / b.0;
        let r = self - b * Dd(q1, 0.0);
        let q2 = r.0 / b.0;
        let r = r - b * Dd(q2, 0.0);
        quick(q1, q2) + Dd(r.0 / b.0, 0.0)
    }
    pub fn abs(self) -> Dd {
        if self.0 < 0.0 || (self.0 == 0.0 && self.1 < 0.0) { -self } else { self }
    }
    fn max(self, o: Dd) -> Dd {
        if self.0 > o.0 || (self.0 == o.0 && self.1 >= o.1) { self } else { o }
    }

    /// (sin, cos) by argument halving and Taylor series.
    pub fn sin_cos(self) -> (Dd, Dd) {
        let k = 8;
        let x = Dd(self.0 / 256.0, self.1 / 256.0);
        let x2 = x * x;
        // sin x and 1 - cos x keep their leading digits through the doublings.
        let (mut s, mut v) = (x, x2.div_f(2.0));
        let (mut a, mut b) = (x, x2.div_f(2.0));
        for i in 1..12 {
            let n = 2.0 * i as f64;
            a = -(a * x2).div_f(n * (n + 1.0));
            b = -(b * x2).div_f((n + 1.0) * (n + 2.0));
            s = s + a;
            v = v + b;
        }
        for _ in 0..k {
            // sin 2x = 2 s (1 - v), 1 - cos 2x = 2 s^2
            let t = s - s * v;
            v = s * s;
            v = v + v;
            s = t + t;
        }
        (s, Dd(1.0, 0.0) - v)
    }

    /// Parse a plain decimal, optionally with an exponent, as the metric does.
    pub fn parse(text: &str) -> Option<Dd> {
        let t = text.trim();
        if t.len() > 100 {
            return None;
        }
        let (neg, t) = match t.as_bytes().first()? {
            b'-' => (true, &t[1..]),
            b'+' => (false, &t[1..]),
            _ => (false, t),
        };
        let (man, exp) = match t.find(['e', 'E']) {
            Some(i) => (&t[..i], t[i + 1..].parse::<i32>().ok()?),
            None => (t, 0),
        };
        let (int, frac) = man.split_once('.').unwrap_or((man, ""));
        if int.is_empty() && frac.is_empty() || !int.bytes().chain(frac.bytes()).all(|c| c.is_ascii_digit()) {
            return None;
        }
        let mut v = Dd(0.0, 0.0);
        let frac = if frac.bytes().all(|c| c == b'0') { "" } else { frac };
        for c in int.bytes().chain(frac.bytes()) {
            v = v * Dd(10.0, 0.0) + Dd((c - b'0') as f64, 0.0);
        }
        let mut e = exp - frac.len() as i32;
        let mut p = Dd(1.0, 0.0);
        let up = e > 0;
        while e != 0 {
            p = p * Dd(10.0, 0.0);
            e -= e.signum();
        }
        v = if up { v * p } else { v.div(p) };
        v.0.is_finite().then_some(if neg { -v } else { v })
    }

    fn exact(self) -> bool {
        self.1 == 0.0 && (self.0 * 1048576.0).fract() == 0.0
    }
}

pub struct Exact {
    x: Dd,
    y: Dd,
    c: Dd,
    s: Dd,
    upright: bool,
}

impl Exact {
    pub fn parse(x: &str, y: &str, a: &str) -> Option<Exact> {
        let (x, y, a) = (Dd::parse(x)?, Dd::parse(y)?, Dd::parse(a)?);
        if x.0.abs() > 1e4 || y.0.abs() > 1e4 || a.0.abs() > 100.0 {
            return None;
        }
        let (s, c) = a.sin_cos();
        Some(Exact { x, y, c, s, upright: a.0 == 0.0 && a.1 == 0.0 })
    }
    fn half(&self) -> Dd {
        let v = self.c.abs() + self.s.abs();
        Dd(0.5 * v.0, 0.5 * v.1)
    }
}

/// True only if the interiors are proved disjoint.
pub fn separated(p: &Exact, q: &Exact) -> bool {
    let (dx, dy) = (q.x - p.x, q.y - p.y);
    if p.upright && q.upright {
        let g = dx.abs().max(dy.abs()) - Dd(1.0, 0.0);
        let exact = [p.x, p.y, q.x, q.y].iter().all(|v| v.exact());
        return g.0 > ERR || (exact && g.0 == 0.0);
    }
    let dot = p.c * q.c + p.s * q.s;
    let cross = p.s * q.c - p.c * q.s;
    let r = dot.abs() + cross.abs() + Dd(1.0, 0.0);
    let r = Dd(0.5 * r.0, 0.5 * r.1);
    let m = (dx * p.c + dy * p.s).abs().max((dy * p.c - dx * p.s).abs());
    let m = m.max((dx * q.c + dy * q.s).abs()).max((dy * q.c - dx * q.s).abs());
    (m - r).0 > ERR
}

/// Bounding side of a packing given as decimal text, or why it is refused.
pub fn check(rows: &[(String, String, String)]) -> Result<f64, String> {
    let mut sq = Vec::with_capacity(rows.len());
    for (i, (x, y, a)) in rows.iter().enumerate() {
        sq.push(Exact::parse(x, y, a).ok_or(format!("square {i}: bad number"))?);
    }
    let pts: Vec<crate::geom::Sq> = sq.iter().map(|s| crate::geom::Sq { x: s.x.0, y: s.y.0, a: 0.0 }).collect();
    for (i, j) in crate::geom::near_pairs(&pts, 1.41422) {
        if !separated(&sq[i], &sq[j]) {
            return Err(format!("squares {i} and {j} overlap or touch undecidably"));
        }
    }
    let span = |v: fn(&Exact) -> Dd| -> f64 {
        let hi = sq.iter().map(|s| v(s) + s.half()).reduce(Dd::max).unwrap();
        let lo = sq.iter().map(|s| s.half() - v(s)).reduce(Dd::max).unwrap();
        (hi + lo).0
    };
    let l = span(|s| s.x).max(span(|s| s.y));
    if l < (rows.len() as f64).sqrt() - 1e-7 {
        return Err("side below the area bound".into());
    }
    Ok(l)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(v: &[(&str, &str, &str)]) -> Vec<(String, String, String)> {
        v.iter().map(|r| (r.0.into(), r.1.into(), r.2.into())).collect()
    }

    #[test]
    fn sine_is_accurate() {
        let (s, c) = Dd::parse("0.5").unwrap().sin_cos();
        let want = Dd::parse("0.47942553860420300027328793521557138808").unwrap();
        assert!((s - want).0.abs() < 1e-30);
        assert!((s * s + c * c - Dd(1.0, 0.0)).0.abs() < 1e-30);
    }

    #[test]
    fn exact_contacts_pass_and_undecidable_ones_fail() {
        assert_eq!(check(&rows(&[("0.5", "0.5", "0"), ("1.5", "0.5", "0")])), Ok(2.0));
        // 0.1 is not a binary fraction, so interval arithmetic can never settle this contact.
        assert!(check(&rows(&[("0.1", "0.5", "0"), ("1.1", "0.5", "0")])).is_err());
        assert!(check(&rows(&[("0.1", "0.5", "0"), ("1.10000000000000000001", "0.5", "0")])).is_ok());
        assert!(check(&rows(&[("0.5", "0.5", "0"), ("1.4999999999999999", "0.5", "0")])).is_err());
    }

    #[test]
    fn goebel_five() {
        let mid = "1.35355339059327376220042218105242451964";
        let hi = "2.20710678118654752440084436210484903928";
        let five = |hi: &str| {
            rows(&[("0.5", "0.5", "0"), (hi, "0.5", "0"), ("0.5", hi, "0"), (hi, hi, "0"), (mid, mid, "0.78539816339744830961566084581987572104")])
        };
        assert!(check(&five(hi)).is_err()); // a touching corner cannot be proved
        assert!(check(&five("2.2071067811865480")).is_err()); // the centre square now touches the lower left only just
        let mut ok = five("2.2071067811865490");
        ok[4].0 = "1.3535533905932745".into();
        ok[4].1 = "1.3535533905932745".into();
        assert!((check(&ok).unwrap() - 2.7071067811865490).abs() < 1e-14);
    }
}

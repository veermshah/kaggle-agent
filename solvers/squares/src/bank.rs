//! State on disk: one file per puzzle and per gadget, each holding the best packing found so far.
//! Files are replaced atomically and only by better ones, so runs can stop, resume and share a directory.
use crate::geom::{Pack, Sq};
use crate::verify;
use std::fs;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

pub fn grid_side(n: usize) -> usize {
    let mut k = (n as f64).sqrt() as usize;
    while k * k < n {
        k += 1;
    }
    k
}

/// Base of the box: the largest K with K*K <= n, or K - 1 for squares themselves is never needed.
pub fn base(n: usize) -> usize {
    let mut k = (n as f64).sqrt() as usize + 1;
    while k * k > n {
        k -= 1;
    }
    k
}

pub fn grid(n: usize) -> Vec<Sq> {
    let k = grid_side(n);
    (0..n).map(|i| Sq { x: (i % k) as f64 + 0.5, y: (i / k) as f64 + 0.5, a: 0.0 }).collect()
}

pub fn text(sq: &[Sq]) -> Vec<(String, String, String)> {
    let f = |v: f64| if v == 0.0 { "0".to_string() } else { format!("{v:?}") };
    sq.iter().map(|s| (f(s.x), f(s.y), f(s.a))).collect()
}

/// Certified side of a packing exactly as it would be submitted.
pub fn certify(sq: &[Sq]) -> Option<f64> {
    verify::check(&text(sq)).ok()
}

/// Turn a nearly feasible packing into one that certifies, at the cost of about 1e-14 in the side.
pub fn certified(p: &Pack) -> Option<(f64, Vec<Sq>)> {
    let mut q = p.clone();
    q.keep = (false, false);
    for s in &mut q.sq {
        if s.a.abs() < 1e-13 {
            s.a = 0.0;
        }
    }
    let g = q.min_gap_pairs().min(0.0);
    if g < -1e-6 {
        return None;
    }
    let mut t = 1.0 + 1.001 * -g + 2e-15;
    for _ in 0..12 {
        let sq: Vec<Sq> = q.sq.iter().map(|s| Sq { x: s.x * t, y: s.y * t, a: s.a }).collect();
        if let Some(l) = certify(&sq) {
            return Some((l, sq));
        }
        t += 4e-15;
    }
    None
}

pub struct Bank {
    pub dir: PathBuf,
}

pub fn write(path: &Path, head: &str, sq: &[Sq]) {
    let tmp = path.with_extension(format!("tmp{:?}", std::thread::current().id()));
    let mut out = String::with_capacity(sq.len() * 60 + 64);
    out.push_str(head);
    out.push('\n');
    for (x, y, a) in text(sq) {
        out.push_str(&format!("{x} {y} {a}\n"));
    }
    fs::File::create(&tmp).and_then(|mut f| f.write_all(out.as_bytes())).expect("write state");
    fs::rename(&tmp, path).expect("replace state");
}

pub fn read(path: &Path) -> Option<(String, Vec<Sq>)> {
    let f = std::io::BufReader::new(fs::File::open(path).ok()?);
    let mut lines = f.lines().map_while(Result::ok);
    let head = lines.next()?;
    let sq = lines
        .filter_map(|l| {
            let v: Vec<f64> = l.split(' ').filter_map(|t| t.parse().ok()).collect();
            (v.len() == 3).then(|| Sq { x: v[0], y: v[1], a: v[2] })
        })
        .collect();
    Some((head, sq))
}

/// Head line of a file: "side source words".
pub fn head_side(h: &str) -> f64 {
    h.split(' ').next().and_then(|t| t.parse().ok()).unwrap_or(f64::MAX)
}

impl Bank {
    pub fn open(dir: &str) -> Bank {
        let dir = PathBuf::from(dir);
        fs::create_dir_all(dir.join("n")).expect("state dir");
        fs::create_dir_all(dir.join("gadgets")).expect("state dir");
        Bank { dir }
    }
    fn path(&self, n: usize) -> PathBuf {
        self.dir.join("n").join(format!("{n:04}.txt"))
    }
    pub fn side(&self, n: usize) -> f64 {
        let head = fs::File::open(self.path(n)).ok().and_then(|f| std::io::BufReader::new(f).lines().next()).and_then(Result::ok);
        head.map_or(f64::MAX, |h| head_side(&h)).min(grid_side(n) as f64)
    }
    pub fn load(&self, n: usize) -> (f64, String, Vec<Sq>) {
        match read(&self.path(n)) {
            Some((h, sq)) if sq.len() == n => (head_side(&h), h.split_once(' ').map_or("", |x| x.1).to_string(), sq),
            _ => (grid_side(n) as f64, "grid".into(), grid(n)),
        }
    }
    /// Certify and keep if better by more than `1e-12`. Returns the gain in the side.
    pub fn offer(&self, n: usize, p: &Pack, source: &str) -> f64 {
        let old = self.side(n);
        if p.sq.len() != n {
            return 0.0;
        }
        match certified(p) {
            Some((l, sq)) if l < old - 1e-12 => {
                write(&self.path(n), &format!("{l:?} {source}"), &sq);
                old - l
            }
            _ => 0.0,
        }
    }
    /// Keep a packing whose exact text already certifies (imports), without touching a digit.
    pub fn offer_exact(&self, n: usize, sq: &[Sq], source: &str) -> f64 {
        let old = self.side(n);
        match certify(sq) {
            Some(l) if l < old - 1e-12 => {
                write(&self.path(n), &format!("{l:?} {source}"), sq);
                old - l
            }
            _ => 0.0,
        }
    }
    pub fn score(&self) -> f64 {
        (1..=1000).map(|n| self.side(n) / (n as f64).sqrt() - 1.0).sum()
    }

    pub fn gadget_path(&self, g: &Pack, dm: usize) -> PathBuf {
        self.dir.join("gadgets").join(format!("{:02}_{:02}_{:02}_{}{}.txt", g.w, g.h, dm, g.keep.0 as u8, g.keep.1 as u8))
    }
    pub fn offer_gadget(&self, g: &Pack, source: &str) -> bool {
        let dm = g.sq.len() - (g.w * g.h) as usize;
        let path = self.gadget_path(g, dm);
        let old = read(&path).map_or(1.0, |r| head_side(&r.0));
        if g.f < old - 1e-11 && g.min_gap() > -1e-11 {
            write(&path, &format!("{:?} {source}", g.f), &g.sq);
            return true;
        }
        false
    }
    pub fn gadgets(&self) -> Vec<(Pack, String)> {
        let mut v = vec![];
        for e in fs::read_dir(self.dir.join("gadgets")).into_iter().flatten().flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            let Some(stem) = name.strip_suffix(".txt") else { continue };
            let t: Vec<&str> = stem.split('_').collect();
            if t.len() != 4 {
                continue;
            }
            let (Ok(w), Ok(h)) = (t[0].parse::<f64>(), t[1].parse::<f64>()) else { continue };
            if let Some((head, sq)) = read(&e.path()) {
                let keep = (t[3].starts_with('1'), t[3].ends_with('1'));
                v.push((Pack { w, h, f: head_side(&head), keep, sq }, head.split_once(' ').map_or("", |x| x.1).to_string()));
            }
        }
        v.sort_by(|a, b| (a.0.w, a.0.h, a.0.sq.len(), a.0.keep).partial_cmp(&(b.0.w, b.0.h, b.0.sq.len(), b.0.keep)).unwrap());
        v
    }
}

/// Read a submission CSV. Columns are found by name; rows of one puzzle must be complete.
pub fn read_csv(path: &str) -> Result<Vec<(usize, Vec<Sq>)>, String> {
    let f = std::io::BufReader::new(fs::File::open(path).map_err(|e| format!("{path}: {e}"))?);
    let mut lines = f.lines().map_while(Result::ok);
    let head: Vec<String> = lines.next().ok_or("empty file")?.split(',').map(|s| s.trim().to_string()).collect();
    let col = |name: &str| head.iter().position(|h| h == name).ok_or(format!("no column {name}"));
    let (cn, ci, cx, cy, ca) = (col("n")?, col("square_id")?, col("x")?, col("y")?, col("angle")?);
    let mut m: std::collections::BTreeMap<usize, Vec<(usize, Sq)>> = Default::default();
    for l in lines {
        let t: Vec<&str> = l.split(',').collect();
        let get = |c: usize| t.get(c).map(|s| s.trim()).ok_or("short row".to_string());
        let num = |c: usize| get(c)?.parse::<f64>().map_err(|e| e.to_string());
        let n: usize = get(cn)?.parse().map_err(|_| "bad n")?;
        let id: usize = get(ci)?.parse().map_err(|_| "bad square_id")?;
        m.entry(n).or_default().push((id, Sq { x: num(cx)?, y: num(cy)?, a: num(ca)? }));
    }
    Ok(m.into_iter()
        .filter_map(|(n, mut v)| {
            v.sort_by_key(|r| r.0);
            (v.len() == n && v.iter().enumerate().all(|(i, r)| r.0 == i)).then(|| (n, v.into_iter().map(|r| r.1).collect()))
        })
        .collect())
}

pub fn write_csv(bank: &Bank, path: &str) -> std::io::Result<()> {
    let mut f = std::io::BufWriter::new(fs::File::create(path)?);
    writeln!(f, "id,n,square_id,x,y,angle")?;
    let mut id = 0;
    for n in 1..=1000 {
        let (_, _, sq) = bank.load(n);
        for (i, (x, y, a)) in text(&sq).iter().enumerate() {
            writeln!(f, "{id},{n},{i},{x},{y},{a}")?;
            id += 1;
        }
    }
    f.flush()
}

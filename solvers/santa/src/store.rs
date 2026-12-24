//! A state directory: the best program per puzzle, unfinished runs, and a log of finished ones.
//!
//! `best/ID.json` holds a program, `running/ID.txt` a run that was broken off, `runs.csv` one line per finished run.
//! Files are replaced by renaming, so a killed process never leaves half a file.

use crate::puzzle::{load_programs, program_from_json, program_to_json, Program, Puzzle};
use crate::verify::replay;
use std::collections::HashMap;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

pub struct Store {
    dir: PathBuf,
}

/// A run that can be continued.
#[derive(Clone, Debug, PartialEq)]
pub struct Running {
    pub kind: String,
    pub seed: u64,
    pub start: usize,
    pub seconds: f64,
    pub done: f64,
    pub values: Vec<u64>,
}

fn replace(path: &Path, text: &str) -> io::Result<()> {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, text)?;
    fs::rename(&tmp, path)
}

impl Store {
    pub fn open(dir: &Path) -> io::Result<Store> {
        fs::create_dir_all(dir.join("best"))?;
        fs::create_dir_all(dir.join("running"))?;
        Ok(Store { dir: dir.into() })
    }
    fn best_path(&self, id: &str) -> PathBuf {
        self.dir.join("best").join(format!("{id}.json"))
    }
    /// The best program; a file that does not pass the verifier counts as missing.
    pub fn best(&self, p: &Puzzle) -> Option<Program> {
        let prog = program_from_json(&fs::read_to_string(self.best_path(&p.id)).ok()?).ok()?;
        replay(p, &prog).ok()?;
        Some(prog)
    }
    /// Keeps `prog` if it is valid and shorter than what is there. Returns the improvement.
    pub fn offer(&self, p: &Puzzle, prog: &Program) -> io::Result<usize> {
        if let Err(e) = replay(p, prog) {
            eprintln!("{}: rejected: {e}", p.id);
            return Ok(0);
        }
        let old = self.best(p).map(|b| b.len());
        if old.is_some_and(|n| n <= prog.len()) {
            return Ok(0);
        }
        replace(&self.best_path(&p.id), &program_to_json(prog))?;
        Ok(old.map_or(0, |n| n - prog.len()))
    }

    pub fn save_running(&self, id: &str, r: &Running) -> io::Result<()> {
        let values: Vec<String> = r.values.iter().map(|v| v.to_string()).collect();
        let text = format!("{} {} {} {} {:.1} {} end\n", r.kind, r.seed, r.start, r.seconds, r.done, values.join(","));
        replace(&self.dir.join("running").join(format!("{id}.txt")), &text)
    }
    pub fn running(&self, id: &str) -> Option<Running> {
        let text = fs::read_to_string(self.dir.join("running").join(format!("{id}.txt"))).ok()?;
        let f: Vec<&str> = text.split_whitespace().collect();
        if f.len() != 7 || f[6] != "end" {
            return None;
        }
        Some(Running {
            kind: f[0].into(),
            seed: f[1].parse().ok()?,
            start: f[2].parse().ok()?,
            seconds: f[3].parse().ok()?,
            done: f[4].parse().ok()?,
            values: f[5].split(',').map(|v| v.parse().ok()).collect::<Option<_>>()?,
        })
    }
    pub fn clear_running(&self, id: &str) {
        let _ = fs::remove_file(self.dir.join("running").join(format!("{id}.txt")));
    }

    pub fn log(&self, line: &str) -> io::Result<()> {
        let path = self.dir.join("runs.csv");
        let new = !path.exists();
        let mut f = fs::OpenOptions::new().create(true).append(true).open(path)?;
        if new {
            writeln!(f, "unix_time,id,family,kind,seed,seconds,start,end,best_before,gain")?;
        }
        writeln!(f, "{line}")
    }
    /// Finished runs per puzzle.
    pub fn rounds(&self) -> HashMap<String, usize> {
        let mut n = HashMap::new();
        for line in fs::read_to_string(self.dir.join("runs.csv")).unwrap_or_default().lines().skip(1) {
            if let Some(id) = line.split(',').nth(1) {
                *n.entry(id.to_string()).or_default() += 1;
            }
        }
        n
    }

    /// Takes over every better program from a submission CSV or another state directory.
    pub fn merge(&self, puzzles: &[Puzzle], from: &Path) -> io::Result<(usize, usize)> {
        let (mut better, mut saved) = (0, 0);
        for (p, prog) in programs(puzzles, from)? {
            let had = self.best(p).is_some();
            let gain = self.offer(p, &prog)?;
            better += (gain > 0 || !had) as usize;
            saved += gain;
        }
        Ok((better, saved))
    }

    /// Writes the submission; fails unless every puzzle has a valid program.
    pub fn export(&self, puzzles: &[Puzzle], out: &Path) -> io::Result<usize> {
        let mut text = String::from("id,program\n");
        let mut total = 0;
        for p in puzzles {
            let b = self.best(p).ok_or_else(|| io::Error::other(format!("no program for {}", p.id)))?;
            total += b.len();
            text += &format!("{},\"{}\"\n", p.id, program_to_json(&b).replace('"', "\"\""));
        }
        replace(out, &text)?;
        Ok(total)
    }
}

/// The programs in a CSV (not verified) or the valid ones in a state directory.
pub fn programs<'a>(puzzles: &'a [Puzzle], from: &Path) -> io::Result<Vec<(&'a Puzzle, Program)>> {
    if from.is_dir() {
        let other = Store { dir: from.into() };
        return Ok(puzzles.iter().filter_map(|p| Some((p, other.best(p)?))).collect());
    }
    let by_id: HashMap<&str, &Puzzle> = puzzles.iter().map(|p| (p.id.as_str(), p)).collect();
    Ok(load_programs(from)?.into_iter().filter_map(|(id, prog)| Some((*by_id.get(id.as_str())?, prog))).collect())
}

/// Lengths of the valid programs in a CSV or a state directory.
pub fn lengths(puzzles: &[Puzzle], from: &Path) -> io::Result<HashMap<String, usize>> {
    let all = programs(puzzles, from)?;
    Ok(all.into_iter().filter(|(p, prog)| replay(p, prog).is_ok()).map(|(p, prog)| (p.id.clone(), prog.len())).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let dir = std::env::temp_dir().join(format!("santa-store-{}", std::process::id()));
        let s = Store::open(&dir).unwrap();
        let p = Puzzle { id: "a".into(), starts: vec![3], targets: vec![6, 12], limit: 100, registers: 48 };
        let prog = |j: &str| program_from_json(j).unwrap();
        let long = prog(r#"[["+",0,0,1],["+",0,1,2],["+",0,2,3]]"#);
        let short = prog(r#"[["+",0,0,1],["+",1,1,2]]"#);
        assert_eq!(s.offer(&p, &prog(r#"[["+",0,0,1]]"#)).unwrap(), 0);
        assert!(s.best(&p).is_none() && s.export(&[p.clone()], &dir.join("x.csv")).is_err());
        s.offer(&p, &long).unwrap();
        assert_eq!(s.offer(&p, &short).unwrap(), 1);
        assert_eq!(s.offer(&p, &long).unwrap(), 0);
        let csv = dir.join("out.csv");
        assert_eq!(s.export(&[p.clone()], &csv).unwrap(), 2);
        let other = Store::open(&dir.join("other")).unwrap();
        assert_eq!(other.merge(&[p.clone()], &csv).unwrap(), (1, 0));
        assert_eq!(other.best(&p).unwrap(), short);
        assert_eq!(other.merge(&[p], &dir).unwrap(), (0, 0));
        let r = Running { kind: "fresh".into(), seed: 5, start: 9, seconds: 60.0, done: 30.0, values: vec![6, 12] };
        s.save_running("a", &r).unwrap();
        assert_eq!(s.running("a"), Some(r));
        s.clear_running("a");
        assert!(s.running("a").is_none());
        s.log("1,a,tiny,fresh,1,2,3,4,5,6").unwrap();
        assert_eq!(s.rounds()["a"], 1);
        fs::remove_dir_all(dir).unwrap();
    }
}

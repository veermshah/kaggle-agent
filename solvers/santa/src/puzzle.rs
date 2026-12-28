//! Puzzles, programs, and the CSV/JSON formats Kaggle uses.

use std::fs;
use std::io;
use std::path::Path;

pub const REGISTERS: usize = 48;
pub const MAX_INSTRUCTIONS: usize = 4096;
pub const MAX_CELL_BYTES: usize = 131_072;

#[derive(Clone, Debug)]
pub struct Puzzle {
    pub id: String,
    pub starts: Vec<u64>,
    pub targets: Vec<u64>,
    pub limit: u64,
    pub registers: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Instr {
    pub op: u8,
    pub a: u8,
    pub b: u8,
    pub d: u8,
}

pub type Program = Vec<Instr>;

/// Splits CSV text into records, honouring quoted cells with doubled quotes.
pub fn csv_records(text: &str) -> Vec<Vec<String>> {
    let (mut rows, mut row, mut cell, mut quoted) = (vec![], vec![], String::new(), false);
    let mut it = text.trim_start_matches('\u{feff}').chars().peekable();
    while let Some(c) = it.next() {
        match c {
            '"' if quoted && it.peek() == Some(&'"') => {
                cell.push('"');
                it.next();
            }
            '"' => quoted = !quoted,
            ',' if !quoted => row.push(std::mem::take(&mut cell)),
            '\n' if !quoted => {
                row.push(std::mem::take(&mut cell));
                rows.push(std::mem::take(&mut row));
            }
            '\r' if !quoted => {}
            _ => cell.push(c),
        }
    }
    if !cell.is_empty() || !row.is_empty() {
        row.push(cell);
        rows.push(row);
    }
    rows
}

fn ints(s: &str) -> Vec<u64> {
    s.split(|c: char| !c.is_ascii_digit()).filter(|x| !x.is_empty()).map(|x| x.parse().expect("integer")).collect()
}

pub fn load_puzzles(path: &Path) -> io::Result<Vec<Puzzle>> {
    let rows = csv_records(&fs::read_to_string(path)?);
    let col = |name: &str| rows[0].iter().position(|c| c == name).unwrap_or_else(|| panic!("missing column {name}"));
    let (id, st, tg, li, re) = (col("id"), col("starting_values"), col("targets"), col("value_limit"), col("registers"));
    Ok(rows[1..]
        .iter()
        .map(|r| Puzzle {
            id: r[id].clone(),
            starts: ints(&r[st]),
            targets: ints(&r[tg]),
            limit: r[li].parse().expect("value_limit"),
            registers: r[re].parse().expect("registers"),
        })
        .collect())
}

impl Puzzle {
    /// The generator's family as far as the targets show it: `independent` targets fill the range evenly, `structured`
    /// ones (shared or multiplicative) spread over all magnitudes, `mixed` has some of both. The number is log2(limit),
    /// rounded down to tens.
    pub fn family(&self) -> String {
        let bits = (self.limit as f64).log2().round();
        let size = if bits < 35.0 { "small".into() } else { format!("{}", (bits / 10.0).floor() * 10.0) };
        let small = self.targets.iter().filter(|&&t| t < self.limit / 20).count() as f64 / self.targets.len() as f64;
        match small {
            _ if bits < 6.0 => "tiny".into(),
            s if s < 0.3 => format!("independent-{size}"),
            s if s < 0.8 => format!("mixed-{size}"),
            _ => "structured".into(),
        }
    }
}

pub fn program_to_json(p: &[Instr]) -> String {
    let mut s = String::with_capacity(p.len() * 14 + 2);
    s.push('[');
    for (i, x) in p.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!("[\"{}\",{},{},{}]", x.op as char, x.a, x.b, x.d));
    }
    s.push(']');
    s
}

/// Parses `[["+",0,1,2],...]`. Strict: anything else is an error.
pub fn program_from_json(s: &str) -> Result<Program, String> {
    let t: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    let body = t.strip_prefix('[').and_then(|x| x.strip_suffix(']')).ok_or("not a JSON array")?;
    if body.is_empty() {
        return Ok(vec![]);
    }
    let body = body.strip_prefix('[').and_then(|x| x.strip_suffix(']')).ok_or("not an array of arrays")?;
    body.split("],[")
        .map(|ins| {
            let f: Vec<&str> = ins.split(',').collect();
            if f.len() != 4 {
                return Err(format!("instruction with {} fields", f.len()));
            }
            let op = match f[0] {
                "\"+\"" => b'+',
                "\"-\"" => b'-',
                "\"*\"" => b'*',
                "\"/\"" => b'/',
                o => return Err(format!("operator {o}")),
            };
            let r = |x: &str| x.parse::<u8>().map_err(|e| format!("register {x}: {e}"));
            Ok(Instr { op, a: r(f[1])?, b: r(f[2])?, d: r(f[3])? })
        })
        .collect()
}

/// Reads an `id,program` CSV; malformed programs are skipped, the verifier judges the rest.
pub fn load_programs(path: &Path) -> io::Result<Vec<(String, Program)>> {
    let rows = csv_records(&fs::read_to_string(path)?);
    Ok(rows.iter().skip(1).filter(|r| r.len() >= 2).filter_map(|r| Some((r[0].clone(), program_from_json(&r[1]).ok()?))).collect())
}

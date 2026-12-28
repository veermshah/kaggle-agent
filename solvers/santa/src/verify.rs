//! The calculator's rules, replayed exactly. Nothing counts unless it passes here.

use crate::puzzle::{program_to_json, Instr, Puzzle, MAX_CELL_BYTES, MAX_INSTRUCTIONS, REGISTERS};

/// Values produced by each instruction, or the first rule the program breaks.
pub fn replay(p: &Puzzle, prog: &[Instr]) -> Result<Vec<u64>, String> {
    if prog.len() > MAX_INSTRUCTIONS {
        return Err(format!("{} instructions", prog.len()));
    }
    let n = p.registers.min(REGISTERS);
    let mut reg: Vec<Option<u64>> = vec![None; n];
    for (i, &v) in p.starts.iter().enumerate() {
        reg[i] = Some(v);
    }
    let mut out = Vec::with_capacity(prog.len());
    for (k, x) in prog.iter().enumerate() {
        let (a, b, d) = (x.a as usize, x.b as usize, x.d as usize);
        if a >= n || b >= n || d >= n {
            return Err(format!("step {k}: register out of range"));
        }
        let (Some(u), Some(v)) = (reg[a], reg[b]) else {
            return Err(format!("step {k}: undefined register"));
        };
        let r = match x.op {
            b'+' => u.checked_add(v),
            b'-' => u.checked_sub(v),
            b'*' => u.checked_mul(v),
            b'/' if u % v == 0 => Some(u / v),
            b'/' => return Err(format!("step {k}: inexact division")),
            _ => return Err(format!("step {k}: unknown operator")),
        };
        match r {
            Some(r) if r >= 1 && r <= p.limit => {
                reg[d] = Some(r);
                out.push(r);
            }
            _ => return Err(format!("step {k}: value out of range")),
        }
    }
    for t in &p.targets {
        if !p.starts.contains(t) && !out.contains(t) {
            return Err(format!("target {t} missing"));
        }
    }
    if program_to_json(prog).len() > MAX_CELL_BYTES {
        return Err("program cell too large".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::puzzle::program_from_json;

    fn toy(limit: u64) -> Puzzle {
        Puzzle { id: "example_0001".into(), starts: vec![3], targets: vec![1, 2, 5, 8], limit, registers: 48 }
    }
    fn run(p: &Puzzle, s: &str) -> Result<Vec<u64>, String> {
        replay(p, &program_from_json(s)?)
    }

    #[test]
    fn worked_example_from_the_data_page() {
        let s = r#"[["/",0,0,1],["-",0,1,2],["+",0,2,3],["+",0,3,4]]"#;
        assert_eq!(run(&toy(9), s).unwrap(), vec![1, 2, 5, 8]);
        assert!(run(&toy(7), s).unwrap_err().contains("out of range"));
    }

    #[test]
    fn broken_rules_are_rejected() {
        let p = toy(100);
        for (s, why) in [
            (r#"[["+",0,1,1]]"#, "undefined"),
            (r#"[["-",0,0,1]]"#, "out of range"),
            (r#"[["+",0,0,1],["/",1,0,2],["/",0,2,3]]"#, "inexact"),
            (r#"[["+",0,48,1]]"#, "register"),
            (r#"[["+",0,0,48]]"#, "register"),
            (r#"[["+",0,0,0]]"#, "missing"),
        ] {
            assert!(run(&p, s).unwrap_err().contains(why), "{s}");
        }
    }

    #[test]
    fn overwritten_targets_stay_covered_and_overflow_is_caught() {
        let s = r#"[["/",0,0,1],["-",0,1,2],["+",0,2,2],["+",0,2,2]]"#;
        assert!(run(&toy(9), s).is_ok());
        let p = Puzzle { id: "x".into(), starts: vec![1 << 40], targets: vec![], limit: 1_000_000_000_000_000_000, registers: 48 };
        assert!(run(&p, r#"[["*",0,0,1]]"#).unwrap_err().contains("out of range"));
    }
}

//! Pure-Rust Parquet-to-JSONL extractor for Stage P7-L1E (`OpenCodeInstruct` & `Cosmopedia-v2`).
//! Zero Python (Operating Law 8). Standalone outside `uor-r4-native` workspace.

use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::{Field, Row};
use serde_json::json;
use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

fn field_to_str(f: &Field) -> Option<&str> {
    match f {
        Field::Str(s) => Some(s.as_str()),
        _ => None,
    }
}

fn field_to_f64(f: &Field) -> Option<f64> {
    match f {
        Field::Double(v) => Some(*v),
        Field::Float(v) => Some(*v as f64),
        Field::Long(v) => Some(*v as f64),
        Field::Int(v) => Some(*v as f64),
        Field::Str(s) => s.parse::<f64>().ok(),
        _ => None,
    }
}

fn collect_parquets(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(rd) = fs::read_dir(dir) {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("parquet") {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

fn find_col(row: &Row, names: &[&str]) -> Option<usize> {
    for (i, (k, _)) in row.get_column_iter().enumerate() {
        if names.contains(&k.as_str()) {
            return Some(i);
        }
    }
    None
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 5 {
        eprintln!("Usage: {} <opencode|cosmopedia> <parquet_dir> <out.jsonl> <max_docs>", args[0]);
        std::process::exit(1);
    }
    let mode = &args[1];
    let dir = Path::new(&args[2]);
    let out_path = Path::new(&args[3]);
    let max_docs: usize = args[4].parse()?;
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }

    let files = collect_parquets(dir);
    if files.is_empty() {
        return Err(format!("No .parquet files found in {}", dir.display()).into());
    }
    let mut w = BufWriter::new(File::create(out_path)?);
    let mut written = 0usize;
    let mut scanned = 0usize;

    let mut js_cnt = 0usize;
    let mut py_cnt = 0usize;
    let mut rs_cnt = 0usize;

    for fp in &files {
        if written >= max_docs {
            break;
        }
        eprintln!("[extract] reading {} (written={}/{})", fp.display(), written, max_docs);
        let file = File::open(fp)?;
        let reader = SerializedFileReader::new(file)?;
        let iter = reader.get_row_iter(None)?;

        let mut col_inp: Option<usize> = None;
        let mut col_out: Option<usize> = None;
        let mut col_sc: Option<usize> = None;
        let mut col_txt: Option<usize> = None;

        for row_res in iter {
            if written >= max_docs {
                break;
            }
            let row = row_res?;
            scanned += 1;

            if mode == "opencode" {
                if col_inp.is_none() {
                    col_inp = find_col(&row, &["input", "instruction", "problem", "prompt"]);
                    col_out = find_col(&row, &["output", "response", "solution"]);
                    col_sc = find_col(&row, &["average_test_score", "score"]);
                    if col_inp.is_none() || col_out.is_none() {
                        let cols: Vec<String> = row.get_column_iter().map(|(k, _)| k.clone()).collect();
                        return Err(format!("Missing input/output cols in {:?}: {:?}", fp, cols).into());
                    }
                }
                let cols: Vec<&Field> = row.get_column_iter().map(|(_, v)| v).collect();
                if let Some(si) = col_sc {
                    if let Some(sc) = field_to_f64(cols[si]) {
                        if sc < 0.99 {
                            continue;
                        }
                    }
                }
                let Some(q_raw) = field_to_str(cols[col_inp.unwrap()]) else { continue };
                let Some(a_raw) = field_to_str(cols[col_out.unwrap()]) else { continue };
                let q = q_raw.trim();
                let a = a_raw.trim();
                if q.len() < 16 || q.len() > 6000 || a.len() < 32 || a.len() > 12000 {
                    continue;
                }
                let al = a.to_ascii_lowercase();
                if al.contains("```javascript") || al.contains("```js") || al.contains("function ") || al.contains("=>") {
                    js_cnt += 1;
                } else if al.contains("```rust") || al.contains("fn ") {
                    rs_cnt += 1;
                } else {
                    py_cnt += 1;
                }
                let obj = json!({ "problem": q, "solution": a });
                serde_json::to_writer(&mut w, &obj)?;
                w.write_all(b"\n")?;
                written += 1;
            } else if mode == "cosmopedia" {
                if col_txt.is_none() {
                    col_txt = find_col(&row, &["text", "content"]);
                    if col_txt.is_none() {
                        let cols: Vec<String> = row.get_column_iter().map(|(k, _)| k.clone()).collect();
                        return Err(format!("Missing text col in {:?}: {:?}", fp, cols).into());
                    }
                }
                let cols: Vec<&Field> = row.get_column_iter().map(|(_, v)| v).collect();
                let Some(t_raw) = field_to_str(cols[col_txt.unwrap()]) else { continue };
                let t = t_raw.trim();
                if t.len() < 128 || t.len() > 16000 {
                    continue;
                }
                let obj = json!({ "text": t });
                serde_json::to_writer(&mut w, &obj)?;
                w.write_all(b"\n")?;
                written += 1;
            } else {
                return Err(format!("Unknown mode: {}", mode).into());
            }
        }
    }
    w.flush()?;
    println!(
        "[extract] DONE mode={} scanned={} written={} (tag_hint py={} js={} rs={}) out={}",
        mode, scanned, written, py_cnt, js_cnt, rs_cnt, out_path.display()
    );
    Ok(())
}

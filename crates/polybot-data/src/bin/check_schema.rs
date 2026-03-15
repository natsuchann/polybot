use polars::prelude::*;

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "data/parquet/markets_latest.parquet".to_string());
    match LazyFrame::scan_parquet(&path, Default::default()) {
        Ok(mut lf) => {
            if let Ok(df) = lf.collect() {
                println!("Total rows: {}", df.height());

                if let Ok(col) = df.column("yes_token_id") {
                    if let Ok(str_col) = col.str() {
                        // Print first 10 values raw, showing full content
                        println!("\nFirst 10 yes_token_id values:");
                        for (i, v) in str_col.into_iter().enumerate() {
                            if i >= 10 {
                                break;
                            }
                            match v {
                                Some(s) => {
                                    let preview = if s.len() > 120 { &s[..120] } else { s };
                                    println!("  [{i}] len={} val={preview}", s.len());
                                }
                                None => println!("  [{i}] NULL"),
                            }
                        }

                        // Find first non-empty, non-bracket value
                        println!("\nFirst 5 non-empty yes_token_ids:");
                        let mut shown = 0;
                        for v in str_col.into_iter() {
                            if let Some(s) = v {
                                if !s.is_empty() && shown < 5 {
                                    let preview = if s.len() > 200 { &s[..200] } else { s };
                                    println!("  len={} val={preview}", s.len());
                                    shown += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        Err(e) => eprintln!("Error: {e}"),
    }
}

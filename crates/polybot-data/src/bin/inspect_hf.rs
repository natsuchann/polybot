use polars::prelude::*;
use std::collections::HashSet;
use std::fs::File;

fn read_parquet_robust(path: &str) -> anyhow::Result<DataFrame> {
    // First try direct read
    let file = File::open(path)?;
    match ParquetReader::new(file).finish() {
        Ok(df) => return Ok(df),
        Err(e) => {
            eprintln!(
                "Direct parquet read failed ({}), reading only safe columns...",
                e
            );
        }
    }

    // Get the arrow schema to find UInt8/UInt16 columns and skip them
    let file2 = File::open(path)?;
    let arrow_schema = ParquetReader::new(file2).schema()?;

    let mut safe_cols: Vec<String> = Vec::new();
    let mut uint_cols: Vec<String> = Vec::new();
    for (name, field) in arrow_schema.iter() {
        let dt_str = format!("{:?}", field.dtype());
        if dt_str.contains("UInt8") || dt_str.contains("UInt16") {
            uint_cols.push(name.to_string());
        } else {
            safe_cols.push(name.to_string());
        }
    }

    eprintln!("Skipping UInt8/UInt16 columns: {:?}", uint_cols);

    // Read only the safe columns
    let file3 = File::open(path)?;
    let df = ParquetReader::new(file3)
        .with_columns(Some(safe_cols))
        .finish()?;

    Ok(df)
}

fn main() -> anyhow::Result<()> {
    let hf_path = std::env::args()
        .nth(1)
        .unwrap_or("data/hf_polymarket/markets.parquet".to_string());

    // Get raw schema from parquet metadata first
    let schema_file = File::open(&hf_path)?;
    let arrow_schema = ParquetReader::new(schema_file).schema()?;

    println!("=== HuggingFace Markets Parquet ===");
    println!("File: {}", hf_path);
    println!("\nRaw Parquet Schema ({} columns):", arrow_schema.len());
    for (name, field) in arrow_schema.iter() {
        println!("  {} : {:?}", name, field.dtype());
    }

    // Read data with robust handling
    let df = read_parquet_robust(&hf_path)?;

    println!("\nRows: {}", df.height());
    println!("Columns: {}", df.width());

    // Closed vs open
    if let Ok(closed) = df.column("closed") {
        let closed = closed.as_materialized_series();
        let closed_count = if let Ok(b) = closed.bool() {
            b.into_iter().filter(|v| v.unwrap_or(false)).count()
        } else if let Ok(i) = closed.i32() {
            i.into_iter().filter(|v| v.unwrap_or(0) == 1).count()
        } else if let Ok(i) = closed.i64() {
            i.into_iter().filter(|v| v.unwrap_or(0) == 1).count()
        } else if let Ok(s) = closed.str() {
            s.into_iter()
                .filter(|v| v.unwrap_or("") == "true" || v.unwrap_or("") == "1")
                .count()
        } else {
            println!("  closed dtype: {:?}", closed.dtype());
            0
        };
        println!(
            "\nResolved (closed): {} / {} ({:.1}%)",
            closed_count,
            df.height(),
            closed_count as f64 / df.height() as f64 * 100.0
        );
    } else {
        println!("\nColumn 'closed' not found");
    }

    // Also check 'active', 'resolved', 'accepting_orders' columns
    for col_name in &[
        "active",
        "resolved",
        "accepting_orders",
        "archived",
        "neg_risk",
    ] {
        if let Ok(c) = df.column(col_name) {
            let c = c.as_materialized_series();
            let true_count = if let Ok(b) = c.bool() {
                b.into_iter().filter(|v| v.unwrap_or(false)).count()
            } else if let Ok(i) = c.i32() {
                i.into_iter().filter(|v| v.unwrap_or(0) == 1).count()
            } else if let Ok(i) = c.i64() {
                i.into_iter().filter(|v| v.unwrap_or(0) == 1).count()
            } else {
                0
            };
            println!(
                "  {} = true: {} / {} ({:.1}%)",
                col_name,
                true_count,
                df.height(),
                true_count as f64 / df.height() as f64 * 100.0
            );
        }
    }

    // Sample outcome_prices
    if let Ok(col) = df.column("outcome_prices") {
        let col = col.as_materialized_series();
        println!("\nSample outcome_prices (dtype: {:?}):", col.dtype());
        if let Ok(s) = col.str() {
            let mut shown = 0;
            for v in s.into_iter() {
                if let Some(val) = v
                    && !val.is_empty()
                    && val != "[]"
                    && shown < 10
                {
                    println!("  {}", val);
                    shown += 1;
                }
            }
            if shown == 0 {
                println!("  (no non-empty string values found)");
            }
        } else {
            println!("  Not a string column, dtype: {:?}", col.dtype());
            println!("  first 5 values: {:?}", col.head(Some(5)));
        }
    } else {
        println!("\nColumn 'outcome_prices' not found. Looking for similar columns...");
        for (name, _) in arrow_schema.iter() {
            let n = name.to_lowercase();
            if (n.contains("outcome") || n.contains("price") || n.contains("result"))
                && let Ok(c) = df.column(name.as_str())
            {
                println!(
                    "  {} : {:?}  first 3: {:?}",
                    name,
                    c.as_materialized_series().dtype(),
                    c.as_materialized_series().head(Some(3))
                );
            }
        }
    }

    // Count clear resolutions
    if let Ok(col) = df.column("outcome_prices") {
        let col = col.as_materialized_series();
        if let Ok(s) = col.str() {
            let mut clear_yes = 0usize;
            let mut clear_no = 0usize;
            let mut ambiguous = 0usize;
            let mut parse_fail = 0usize;
            for val in s.into_iter().flatten() {
                {
                    // Handle Python-style single quotes: ['1', '0'] -> ["1", "0"]
                    let fixed = val.replace('\'', "\"");
                    let json_val = if fixed != val { &fixed } else { val };

                    // Try as JSON array of strings first
                    if let Ok(prices) = serde_json::from_str::<Vec<String>>(json_val)
                        && prices.len() >= 2
                    {
                        let p1: f64 = prices[0].parse().unwrap_or(0.5);
                        let p2: f64 = prices[1].parse().unwrap_or(0.5);
                        if p1 > 0.9 {
                            clear_yes += 1;
                        } else if p2 > 0.9 {
                            clear_no += 1;
                        } else {
                            ambiguous += 1;
                        }
                        continue;
                    }
                    // Try as array of numbers
                    if let Ok(prices) = serde_json::from_str::<Vec<f64>>(json_val)
                        && prices.len() >= 2
                    {
                        if prices[0] > 0.9 {
                            clear_yes += 1;
                        } else if prices[1] > 0.9 {
                            clear_no += 1;
                        } else {
                            ambiguous += 1;
                        }
                        continue;
                    }
                    if !val.is_empty() && val != "[]" {
                        parse_fail += 1;
                    }
                }
            }
            println!("\nOutcome distribution:");
            println!("  YES won (p1 > 0.9): {}", clear_yes);
            println!("  NO won (p2 > 0.9): {}", clear_no);
            println!("  Ambiguous: {}", ambiguous);
            println!(
                "  Total with outcomes: {}",
                clear_yes + clear_no + ambiguous
            );
            if parse_fail > 0 {
                println!("  Parse failures: {}", parse_fail);
            }
        }
    }

    // Cross-reference with our trades
    let trades_path = "data/backtest/trades.parquet";
    if std::path::Path::new(trades_path).exists() {
        match read_parquet_robust(trades_path) {
            Ok(trades) => {
                if let Ok(trade_col) = trades.column("condition_id") {
                    let trade_cids: HashSet<String> = trade_col
                        .as_materialized_series()
                        .str()?
                        .into_iter()
                        .filter_map(|v| v.map(|s| s.to_string()))
                        .collect();

                    if let Ok(hf_cids) = df.column("condition_id") {
                        let hf_cids = hf_cids.as_materialized_series();
                        if let Ok(s) = hf_cids.str() {
                            let matched = s
                                .into_iter()
                                .filter(|v| v.map(|cid| trade_cids.contains(cid)).unwrap_or(false))
                                .count();
                            let hf_unique: HashSet<String> = s
                                .into_iter()
                                .filter_map(|v| v.map(|s| s.to_string()))
                                .collect();
                            println!("\nCross-reference with our trades:");
                            println!("  HF markets total rows: {}", df.height());
                            println!("  HF unique condition_ids: {}", hf_unique.len());
                            println!("  Our trade condition_ids: {}", trade_cids.len());
                            println!(
                                "  Matched: {} ({:.1}% of our trades)",
                                matched,
                                matched as f64 / trade_cids.len().max(1) as f64 * 100.0
                            );
                        }
                    } else {
                        println!("\nCross-reference: 'condition_id' not in HF data");
                    }
                } else {
                    println!("\nCross-reference: 'condition_id' not in trades data");
                }
            }
            Err(e) => println!("\nCross-reference: failed to read trades: {}", e),
        }
    } else {
        println!(
            "\nCross-reference: trades file not found at {}",
            trades_path
        );
    }

    // Sample questions
    if let Ok(col) = df.column("question") {
        let col = col.as_materialized_series();
        if let Ok(s) = col.str() {
            println!("\nSample questions:");
            for (i, v) in s.into_iter().enumerate() {
                if i >= 5 {
                    break;
                }
                if let Some(q) = v {
                    println!("  [{}] {}", i, q);
                }
            }
        }
    }

    // Event title distribution
    if let Ok(col) = df.column("event_title") {
        let col = col.as_materialized_series();
        if let Ok(s) = col.str() {
            let mut counts: std::collections::HashMap<String, usize> =
                std::collections::HashMap::new();
            for v in s.into_iter() {
                if let Some(title) = v
                    && !title.is_empty()
                {
                    *counts.entry(title.to_string()).or_default() += 1;
                }
            }
            let mut sorted: Vec<_> = counts.into_iter().collect();
            sorted.sort_by(|a, b| b.1.cmp(&a.1));
            println!("\nTop 20 event categories ({} unique):", sorted.len());
            for (title, count) in sorted.iter().take(20) {
                println!("  {:>6} | {}", count, title);
            }
        }
    }

    // Look for fee-related columns
    println!("\nFee-related columns:");
    let fee_keywords = ["fee", "reward", "commission", "cost", "spread"];
    let mut found_fee = false;
    for (name, _) in arrow_schema.iter() {
        let name_lower = name.to_lowercase();
        for kw in &fee_keywords {
            if name_lower.contains(kw) {
                if let Ok(c) = df.column(name.as_str()) {
                    let s = c.as_materialized_series();
                    println!("  {} : {:?}", name, s.dtype());
                    println!("    first 5: {:?}", s.head(Some(5)));
                }
                found_fee = true;
            }
        }
    }
    if !found_fee {
        println!("  (none found)");
    }

    // Null counts per column
    println!("\nNull counts per column:");
    for (name, _) in arrow_schema.iter() {
        if let Ok(c) = df.column(name.as_str()) {
            let nulls = c.as_materialized_series().null_count();
            if nulls > 0 {
                println!(
                    "  {} : {} nulls ({:.1}%)",
                    name,
                    nulls,
                    nulls as f64 / df.height() as f64 * 100.0
                );
            }
        }
    }

    Ok(())
}

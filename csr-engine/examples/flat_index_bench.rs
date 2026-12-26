//! Scale check for the flat int8 index: build N synthetic vectors, reopen the
//! index as a fresh process would, and report search latency and memory.
//!
//!   cargo run --release --example flat_index_bench -- 820000 /tmp/idx

use std::time::Instant;

use csr_engine::search::SearchEngine;

fn rss() -> String {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    status
        .lines()
        .filter(|l| l.starts_with("VmRSS") || l.starts_with("RssAnon") || l.starts_with("RssFile"))
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect::<Vec<_>>()
        .join(", ")
}

// xorshift: deterministic, no extra dependency.
fn vector(seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..384)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

fn main() {
    let mut args = std::env::args().skip(1);
    let n: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(100_000);
    let dir = std::path::PathBuf::from(
        args.next()
            .unwrap_or_else(|| "/tmp/flat-index-bench".into()),
    );
    let _ = std::fs::remove_dir_all(&dir);

    let t = Instant::now();
    let mut engine = SearchEngine::open(&dir).expect("open");
    for i in 0..n {
        engine.insert_chunk(
            format!("{:08x}-0000-4000-8000-{:012x}", i, i),
            vector(i as u64),
        );
        if (i + 1) % 20_000 == 0 {
            engine.dump_to_disk(&dir, i + 1, 0).expect("dump");
        }
    }
    engine.dump_to_disk(&dir, n, 0).expect("dump");
    println!("build: {n} vectors in {:.1}s", t.elapsed().as_secs_f64());
    drop(engine);

    let t = Instant::now();
    let engine = SearchEngine::open(&dir).expect("reopen");
    println!(
        "open: {:.0} ms, {} chunks; {}",
        t.elapsed().as_secs_f64() * 1000.0,
        engine.chunk_count(),
        rss()
    );

    let mut times = Vec::new();
    for q in 0..20u64 {
        let probe = (q as usize * 7919) % n;
        let t = Instant::now();
        let r = engine.search_chunks(&vector(probe as u64), 10, 0.3);
        times.push(t.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(
            r[0].id,
            format!("{:08x}-0000-4000-8000-{:012x}", probe, probe)
        );
    }
    let first = times[0];
    times.sort_by(|a, b| a.total_cmp(b));
    println!(
        "search: first {:.1} ms, p50 {:.1} ms, max {:.1} ms; {}",
        first,
        times[times.len() / 2],
        times[times.len() - 1],
        rss()
    );

    let allowed: std::collections::HashSet<String> = (0..n)
        .step_by(4)
        .map(|i| format!("{:08x}-0000-4000-8000-{:012x}", i, i))
        .collect();
    let t = Instant::now();
    let r = engine.search_chunks_filtered(&vector(8), 10, 0.3, &allowed);
    println!(
        "filtered ({} allowed): {:.1} ms, top {}",
        allowed.len(),
        t.elapsed().as_secs_f64() * 1000.0,
        r[0].id
    );
}

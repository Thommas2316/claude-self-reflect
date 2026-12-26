//! Memory left behind by embedding: embed N long documents in one call, then
//! report what the idle process still holds.
//!
//!   cargo run --release --example embed_rss -- 256
//!   CSR_ORT_ARENA=1 cargo run --release --example embed_rss -- 256

use csr_engine::embeddings::EmbeddingEngine;

fn rss() -> String {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    status
        .lines()
        .filter(|l| l.starts_with("VmHWM") || l.starts_with("RssAnon"))
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect::<Vec<_>>()
        .join(", ")
}

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|a| a.parse().ok())
        .unwrap_or(256);
    let engine = EmbeddingEngine::new().expect("model");
    println!("loaded: {}", rss());
    let docs: Vec<String> = (0..n)
        .map(|i| format!("document {i} ").repeat(60 + (i % 7) * 60))
        .collect();
    let refs: Vec<&str> = docs.iter().map(|s| s.as_str()).collect();
    for round in 0..3 {
        let t = std::time::Instant::now();
        let out = engine.embed(&refs).expect("embed");
        println!(
            "round {round}: {} vectors in {:.1}s; {}",
            out.len(),
            t.elapsed().as_secs_f64(),
            rss()
        );
    }
    std::thread::sleep(std::time::Duration::from_secs(2));
    println!("idle: {}", rss());
}

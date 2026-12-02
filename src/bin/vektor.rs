use std::hint::black_box;
use std::time::Instant;

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(200_000_000);

    let a = vec![1.0f64; n];
    let b = vec![2.0f64; n];
    let mut c = vec![0.0f64; n];

    let start = Instant::now();

    for i in 0..n {
        c[i] = a[i] + b[i];
    }

    let elapsed = start.elapsed();
    black_box(&c);

    // Hitung checksum untuk mencegah Dead Code Elimination (DCE)
    let mut checksum = 0.0f64;
    for &val in c.iter() {
        checksum += val;
    }
    black_box(checksum);

    let ms = elapsed.as_secs_f64() * 1000.0;
    println!("Waktu Vektor (Sekuensial Rust): {:.2} ms", ms);
    println!("Checksum: {:.1}", checksum);
    println!(
        "[HASIL] Program: Vektor | Tipe: Sekuensial Rust | N: {} | Waktu: {:.3} ms | Comm: 0.000 ms | Compute: {:.3} ms | Checksum: {:.1}",
        n, ms, ms, checksum
    );
}

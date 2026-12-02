use std::hint::black_box;
use std::time::Instant;

#[inline(never)]
fn pretouch_memory(buf: &mut [f64]) {
    for elem in buf.iter_mut().step_by(512) {
        let v = black_box(*elem);
        *elem = black_box(v);
    }
    if let Some(last) = buf.last_mut() {
        let v = black_box(*last);
        *last = black_box(v);
    }
}

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(200_000_000);

    // Reuse buffer a sebagai penyimpan hasil untuk efisiensi RAM & kesetaraan dengan MPI
    let mut a = vec![1.0f64; n];
    let mut b = vec![2.0f64; n];
    pretouch_memory(&mut a);
    pretouch_memory(&mut b);

    let start = Instant::now();

    for (a_elem, &b_elem) in a.iter_mut().zip(b.iter()) {
        *a_elem += b_elem;
    }

    let elapsed = start.elapsed();
    black_box(&a);

    // Hitung checksum untuk mencegah Dead Code Elimination (DCE)
    let mut checksum = 0.0f64;
    for &val in a.iter() {
        checksum += val;
    }
    black_box(checksum);

    let ms = elapsed.as_secs_f64() * 1000.0;
    println!("Waktu Vektor (Sekuensial Rust): {:.3} ms", ms);
    println!("Checksum: {:.1}", checksum);
    println!(
        "[HASIL] Program: Vektor | Tipe: Sekuensial Rust | N: {} | Waktu: {:.3} ms | Comm: 0.000 ms | Compute: {:.3} ms | Checksum: {:.1}",
        n, ms, ms, checksum
    );
}

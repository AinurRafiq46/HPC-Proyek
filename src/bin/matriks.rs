use std::hint::black_box;
use std::time::Instant;

fn main() {
    let n = 2048;

    let a = vec![1.0f64; n * n];
    let b = vec![2.0f64; n * n];
    let mut c = vec![0.0f64; n * n];

    let start = Instant::now();

    #[cfg(feature = "explicitsimd")]
    {
        // Slice-zip vectorized loop: menghilangkan bounds-check dan mengaktifkan auto-vectorization optimal
        for i in 0..n {
            let (_, c_rest) = c.split_at_mut(i * n);
            let c_row = &mut c_rest[0..n];
            for k in 0..n {
                let r = a[i * n + k];
                let b_row = &b[k * n..(k + 1) * n];
                for (c_elem, &b_elem) in c_row.iter_mut().zip(b_row.iter()) {
                    *c_elem += r * b_elem;
                }
            }
        }
    }

    #[cfg(not(feature = "explicitsimd"))]
    {
        // Loop i-k-j standar
        for i in 0..n {
            for k in 0..n {
                let r = a[i * n + k];
                for j in 0..n {
                    c[i * n + j] += r * b[k * n + j];
                }
            }
        }
    }

    let elapsed = start.elapsed();
    black_box(&c);

    let mut checksum = 0.0f64;
    for &val in c.iter() {
        checksum += val;
    }
    black_box(checksum);

    let ms = elapsed.as_secs_f64() * 1000.0;
    println!("Waktu Matriks (Sekuensial Rust): {:.2} ms", ms);
    println!("Checksum: {:.1}", checksum);
    println!(
        "[HASIL] Program: Matriks | Tipe: Sekuensial Rust | N: {} | Waktu: {:.3} ms | Checksum: {:.1}",
        n, ms, checksum
    );
}

use std::hint::black_box;
use std::time::Instant;

const BLOCK_SIZE: usize = 64;

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096);

    let a = vec![1.0f64; n * n];
    let b = vec![2.0f64; n * n];
    let mut c = vec![0.0f64; n * n];

    let start = Instant::now();

    #[cfg(feature = "explicitsimd")]
    {
        // Cache-tiled slice-zip vectorized loop
        for ii in (0..n).step_by(BLOCK_SIZE) {
            let i_end = (ii + BLOCK_SIZE).min(n);
            for kk in (0..n).step_by(BLOCK_SIZE) {
                let k_end = (kk + BLOCK_SIZE).min(n);
                for jj in (0..n).step_by(BLOCK_SIZE) {
                    let j_end = (jj + BLOCK_SIZE).min(n);
                    for i in ii..i_end {
                        let (_, c_rest) = c.split_at_mut(i * n);
                        let c_tile = &mut c_rest[jj..j_end];
                        for k in kk..k_end {
                            let r = a[i * n + k];
                            let b_tile = &b[k * n + jj..k * n + j_end];
                            for (c_elem, &b_elem) in c_tile.iter_mut().zip(b_tile.iter()) {
                                *c_elem += r * b_elem;
                            }
                        }
                    }
                }
            }
        }
    }

    #[cfg(not(feature = "explicitsimd"))]
    {
        // Cache-tiled loop i-k-j standar
        for ii in (0..n).step_by(BLOCK_SIZE) {
            let i_end = (ii + BLOCK_SIZE).min(n);
            for kk in (0..n).step_by(BLOCK_SIZE) {
                let k_end = (kk + BLOCK_SIZE).min(n);
                for jj in (0..n).step_by(BLOCK_SIZE) {
                    let j_end = (jj + BLOCK_SIZE).min(n);
                    for i in ii..i_end {
                        for k in kk..k_end {
                            let r = a[i * n + k];
                            for j in jj..j_end {
                                c[i * n + j] += r * b[k * n + j];
                            }
                        }
                    }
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
        "[HASIL] Program: Matriks | Tipe: Sekuensial Rust | N: {} | Waktu: {:.3} ms | Comm: 0.000 ms | Compute: {:.3} ms | Checksum: {:.1}",
        n, ms, ms, checksum
    );
}

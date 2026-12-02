use std::hint::black_box;
use std::time::Instant;

const BLOCK_SIZE: usize = 64;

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

fn matmul_ikj_local(local_a: &[f64], b: &[f64], local_c: &mut [f64], local_rows: usize, n: usize) {
    #[cfg(feature = "explicitsimd")]
    {
        // Cache-tiled 8-wide unrolled loop untuk mengisi penuh pipa AVX2 / NEON FMA
        for ii in (0..local_rows).step_by(BLOCK_SIZE) {
            let i_end = (ii + BLOCK_SIZE).min(local_rows);
            for kk in (0..n).step_by(BLOCK_SIZE) {
                let k_end = (kk + BLOCK_SIZE).min(n);
                for jj in (0..n).step_by(BLOCK_SIZE) {
                    let j_end = (jj + BLOCK_SIZE).min(n);
                    for i in ii..i_end {
                        let c_tile = &mut local_c[i * n + jj..i * n + j_end];
                        let a_row = &local_a[i * n..i * n + k_end];
                        for (k_rel, &r) in a_row[kk..k_end].iter().enumerate() {
                            let k = kk + k_rel;
                            let b_tile = &b[k * n + jj..k * n + j_end];

                            let mut c_chunks = c_tile.chunks_exact_mut(8);
                            let mut b_chunks = b_tile.chunks_exact(8);
                            for (c8, b8) in (&mut c_chunks).zip(&mut b_chunks) {
                                c8[0] += r * b8[0];
                                c8[1] += r * b8[1];
                                c8[2] += r * b8[2];
                                c8[3] += r * b8[3];
                                c8[4] += r * b8[4];
                                c8[5] += r * b8[5];
                                c8[6] += r * b8[6];
                                c8[7] += r * b8[7];
                            }
                            for (ce, &be) in c_chunks
                                .into_remainder()
                                .iter_mut()
                                .zip(b_chunks.remainder().iter())
                            {
                                *ce += r * be;
                            }
                        }
                    }
                }
            }
        }
    }

    #[cfg(not(feature = "explicitsimd"))]
    {
        // Cache-tiled slice-zip per blok untuk menghilangkan bounds-check pada autosimd
        // (tetap skalar pada nosimd via -C no-vectorize-loops -C no-vectorize-slp)
        for ii in (0..local_rows).step_by(BLOCK_SIZE) {
            let i_end = (ii + BLOCK_SIZE).min(local_rows);
            for kk in (0..n).step_by(BLOCK_SIZE) {
                let k_end = (kk + BLOCK_SIZE).min(n);
                for jj in (0..n).step_by(BLOCK_SIZE) {
                    let j_end = (jj + BLOCK_SIZE).min(n);
                    for i in ii..i_end {
                        let c_tile = &mut local_c[i * n + jj..i * n + j_end];
                        for k in kk..k_end {
                            let r = local_a[i * n + k];
                            let b_tile = &b[k * n + jj..k * n + j_end];
                            for (ce, &be) in c_tile.iter_mut().zip(b_tile.iter()) {
                                *ce += r * be;
                            }
                        }
                    }
                }
            }
        }
    }
}

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096);

    let total_elems = n * n;
    let mut a = vec![1.0f64; total_elems];
    let mut b = vec![2.0f64; total_elems];
    let mut c = vec![0.0f64; total_elems];

    pretouch_memory(&mut a);
    pretouch_memory(&mut b);
    pretouch_memory(&mut c);

    let start = Instant::now();

    matmul_ikj_local(&a, &b, &mut c, n, n);

    let elapsed = start.elapsed();
    black_box(&c);

    let mut checksum = 0.0f64;
    for &val in c.iter() {
        checksum += val;
    }
    black_box(checksum);

    let ms = elapsed.as_secs_f64() * 1000.0;
    println!("Waktu Matriks (Sekuensial Rust): {:.3} ms", ms);
    println!("Checksum: {:.1}", checksum);
    println!(
        "[HASIL] Program: Matriks | Tipe: Sekuensial Rust | N: {} | Waktu: {:.3} ms | Comm: 0.000 ms | Compute: {:.3} ms | Checksum: {:.1}",
        n, ms, ms, checksum
    );
}

use std::hint::black_box;
use std::mem::swap;
use std::time::Instant;

const KERNEL: [[f64; 5]; 5] = [
    [1.0 / 256.0,  4.0 / 256.0,  6.0 / 256.0,  4.0 / 256.0, 1.0 / 256.0],
    [4.0 / 256.0, 16.0 / 256.0, 24.0 / 256.0, 16.0 / 256.0, 4.0 / 256.0],
    [6.0 / 256.0, 24.0 / 256.0, 36.0 / 256.0, 24.0 / 256.0, 6.0 / 256.0],
    [4.0 / 256.0, 16.0 / 256.0, 24.0 / 256.0, 16.0 / 256.0, 4.0 / 256.0],
    [1.0 / 256.0,  4.0 / 256.0,  6.0 / 256.0,  4.0 / 256.0, 1.0 / 256.0],
];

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

#[inline(never)]
fn conv_2d_local_compute(
    in_with_halo: &[f64],
    out_inner: &mut [f64],
    local_rows: usize,
    n: usize,
    r: usize,
) {
    let n_s = n as isize;
    let r_s = r as isize;

    #[cfg(feature = "explicitsimd")]
    {
        for r_idx in 0..local_rows {
            let i_halo = r_idx + r;
            let out_row = &mut out_inner[r_idx * n..(r_idx + 1) * n];
            let left_end = r.min(n);

            // Left boundary
            for j in 0..left_end {
                let mut sum = 0.0f64;
                for ki in -r_s..=r_s {
                    let ni_halo = (i_halo as isize + ki) as usize;
                    let in_row_off = ni_halo * n;
                    for kj in -r_s..=r_s {
                        let nj = j as isize + kj;
                        if nj >= 0 && nj < n_s {
                            sum += in_with_halo[in_row_off + nj as usize]
                                * KERNEL[(ki + r_s) as usize][(kj + r_s) as usize];
                        }
                    }
                }
                out_row[j] = sum;
            }

            // Bulk vectorized inner region [r..n - r]
            if n > 2 * r {
                out_row[r..n - r].fill(0.0);
                for ki in -r_s..=r_s {
                    let ni_halo = (i_halo as isize + ki) as usize;
                    let in_row = &in_with_halo[ni_halo * n..(ni_halo + 1) * n];
                    for kj in -r_s..=r_s {
                        let w = KERNEL[(ki + r_s) as usize][(kj + r_s) as usize];
                        let start_idx = (r_s + kj) as usize;
                        let end_idx = (n_s - r_s + kj) as usize;
                        let in_slice = &in_row[start_idx..end_idx];
                        let out_slice = &mut out_row[r..n - r];
                        for (dst, &src) in out_slice.iter_mut().zip(in_slice.iter()) {
                            *dst += src * w;
                        }
                    }
                }
            }

            // Right boundary
            let right_start = r.max(n.saturating_sub(r));
            for j in right_start..n {
                let mut sum = 0.0f64;
                for ki in -r_s..=r_s {
                    let ni_halo = (i_halo as isize + ki) as usize;
                    let in_row_off = ni_halo * n;
                    for kj in -r_s..=r_s {
                        let nj = j as isize + kj;
                        if nj >= 0 && nj < n_s {
                            sum += in_with_halo[in_row_off + nj as usize]
                                * KERNEL[(ki + r_s) as usize][(kj + r_s) as usize];
                        }
                    }
                }
                out_row[j] = sum;
            }
        }
    }

    #[cfg(not(feature = "explicitsimd"))]
    {
        for r_idx in 0..local_rows {
            let i_halo = r_idx + r;
            let out_row = &mut out_inner[r_idx * n..(r_idx + 1) * n];
            for j in 0..n {
                let mut sum = 0.0f64;
                for ki in -r_s..=r_s {
                    let ni_halo = (i_halo as isize + ki) as usize;
                    let in_row_off = ni_halo * n;
                    for kj in -r_s..=r_s {
                        let nj = j as isize + kj;
                        if nj >= 0 && nj < n_s {
                            sum += in_with_halo[in_row_off + nj as usize]
                                * KERNEL[(ki + r_s) as usize][(kj + r_s) as usize];
                        }
                    }
                }
                out_row[j] = sum;
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(4096);
    let iters: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(30);
    let r: usize = 2;

    let padded_elems = (n + 2 * r) * n;
    let mut input = vec![0.0f64; padded_elems];
    let mut output = vec![0.0f64; padded_elems];

    for i in 0..n {
        let row_off = (i + r) * n;
        for j in 0..n {
            input[row_off + j] = ((i + j) % 10) as f64;
        }
    }

    pretouch_memory(&mut input);
    pretouch_memory(&mut output);

    let start = Instant::now();

    for _ in 0..iters {
        conv_2d_local_compute(&input, &mut output[r * n..(n + r) * n], n, n, r);
        swap(&mut input, &mut output);
    }

    let elapsed = start.elapsed();
    let final_slice = &input[r * n..(n + r) * n];
    black_box(final_slice);

    let mut checksum = 0.0f64;
    for &val in final_slice.iter() {
        checksum += val;
    }
    black_box(checksum);

    let ms = elapsed.as_secs_f64() * 1000.0;
    println!(
        "Waktu Konvolusi (Sekuensial Rust, {} Iterasi): {:.3} ms",
        iters, ms
    );
    println!("Checksum: {:.6}", checksum);
    println!(
        "[HASIL] Program: Konvolusi | Tipe: Sekuensial Rust | N: {} | Iters: {} | Waktu: {:.3} ms | Comm: 0.000 ms | Compute: {:.3} ms | Checksum: {:.6}",
        n, iters, ms, ms, checksum
    );
}

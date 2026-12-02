use std::hint::black_box;
use std::time::Instant;

const KERNEL: [[f64; 5]; 5] = [
    [1.0 / 256.0,  4.0 / 256.0,  6.0 / 256.0,  4.0 / 256.0, 1.0 / 256.0],
    [4.0 / 256.0, 16.0 / 256.0, 24.0 / 256.0, 16.0 / 256.0, 4.0 / 256.0],
    [6.0 / 256.0, 24.0 / 256.0, 36.0 / 256.0, 24.0 / 256.0, 6.0 / 256.0],
    [4.0 / 256.0, 16.0 / 256.0, 24.0 / 256.0, 16.0 / 256.0, 4.0 / 256.0],
    [1.0 / 256.0,  4.0 / 256.0,  6.0 / 256.0,  4.0 / 256.0, 1.0 / 256.0],
];

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(8192);
    let r: usize = 2;
    let mut input = vec![0.0f64; n * n];
    let mut output = vec![0.0f64; n * n];

    for i in 0..n {
        for j in 0..n {
            input[i * n + j] = ((i + j) % 10) as f64 * 1.0;
        }
    }

    let start = Instant::now();

    #[cfg(feature = "explicitsimd")]
    {
        // Pola slice-zip / chunked inner loops untuk auto-vectorization optimal
        for i in 0..n {
            let (_, out_rest) = output.split_at_mut(i * n);
            let out_row = &mut out_rest[0..n];

            // Left boundary
            for j in 0..r {
                let mut sum = 0.0f64;
                for ki in -(r as isize)..=(r as isize) {
                    let ni = i as isize + ki;
                    if ni < 0 || ni >= n as isize {
                        continue;
                    }
                    for kj in -(r as isize)..=(r as isize) {
                        let nj = j as isize + kj;
                        if nj >= 0 && nj < n as isize {
                            sum += input[ni as usize * n + nj as usize]
                                * KERNEL[(ki + r as isize) as usize][(kj + r as isize) as usize];
                        }
                    }
                }
                out_row[j] = sum;
            }

            // Bulk vectorized inner region [r..n - r]
            for ki in -(r as isize)..=(r as isize) {
                let ni = i as isize + ki;
                if ni < 0 || ni >= n as isize {
                    continue;
                }
                let in_row = &input[ni as usize * n..(ni as usize + 1) * n];
                for kj in -(r as isize)..=(r as isize) {
                    let w = KERNEL[(ki + r as isize) as usize][(kj + r as isize) as usize];
                    let in_slice = &in_row[(r as isize + kj) as usize..(n as isize - r as isize + kj) as usize];
                    let out_slice = &mut out_row[r..n - r];
                    for (dst, &src) in out_slice.iter_mut().zip(in_slice.iter()) {
                        *dst += src * w;
                    }
                }
            }

            // Right boundary
            for j in n - r..n {
                let mut sum = 0.0f64;
                for ki in -(r as isize)..=(r as isize) {
                    let ni = i as isize + ki;
                    if ni < 0 || ni >= n as isize {
                        continue;
                    }
                    for kj in -(r as isize)..=(r as isize) {
                        let nj = j as isize + kj;
                        if nj >= 0 && nj < n as isize {
                            sum += input[ni as usize * n + nj as usize]
                                * KERNEL[(ki + r as isize) as usize][(kj + r as isize) as usize];
                        }
                    }
                }
                out_row[j] = sum;
            }
        }
    }

    #[cfg(not(feature = "explicitsimd"))]
    {
        for i in 0..n {
            for j in 0..n {
                let mut sum = 0.0f64;
                for ki in -(r as isize)..=(r as isize) {
                    let ni = i as isize + ki;
                    if ni < 0 || ni >= n as isize {
                        continue;
                    }
                    for kj in -(r as isize)..=(r as isize) {
                        let nj = j as isize + kj;
                        if nj >= 0 && nj < n as isize {
                            sum += input[ni as usize * n + nj as usize]
                                * KERNEL[(ki + r as isize) as usize][(kj + r as isize) as usize];
                        }
                    }
                }
                output[i * n + j] = sum;
            }
        }
    }

    let elapsed = start.elapsed();
    black_box(&output);

    let mut checksum = 0.0f64;
    for &val in output.iter() {
        checksum += val;
    }
    black_box(checksum);

    let ms = elapsed.as_secs_f64() * 1000.0;
    println!("Waktu Konvolusi (Sekuensial Rust): {:.2} ms", ms);
    println!("Checksum: {:.6}", checksum);
    println!(
        "[HASIL] Program: Konvolusi | Tipe: Sekuensial Rust | N: {} | Waktu: {:.3} ms | Comm: 0.000 ms | Compute: {:.3} ms | Checksum: {:.6}",
        n, ms, ms, checksum
    );
}

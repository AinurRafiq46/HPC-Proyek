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
    let n = 4096;
    let mut input = vec![0.0f64; n * n];
    let mut output = vec![0.0f64; n * n];

    // Inisialisasi deterministik identik dengan C++
    for i in 0..n {
        for j in 0..n {
            input[i * n + j] = ((i + j) % 10) as f64 * 1.0;
        }
    }

    let start = Instant::now();

    for i in 0..n {
        for j in 0..n {
            let mut sum = 0.0f64;
            for ki in -2..=2 {
                let ni = i as isize + ki;
                if ni < 0 || ni >= n as isize {
                    continue;
                }
                for kj in -2..=2 {
                    let nj = j as isize + kj;
                    if nj < 0 || nj >= n as isize {
                        continue;
                    }
                    sum += input[ni as usize * n + nj as usize]
                        * KERNEL[(ki + 2) as usize][(kj + 2) as usize];
                }
            }
            output[i * n + j] = sum;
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
        "[HASIL] Program: Konvolusi | Tipe: Sekuensial Rust | N: {} | Waktu: {:.3} ms | Checksum: {:.6}",
        n, ms, checksum
    );
}

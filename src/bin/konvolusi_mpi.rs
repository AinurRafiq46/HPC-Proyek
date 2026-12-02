use mpi::datatype::{Partition, PartitionMut};
use mpi::request::{scope, WaitGuard};
use mpi::traits::*;
use mpi::Count;
use std::hint::black_box;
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

fn conv_2d_local_compute(
    local_with_halo: &[f64],
    local_out: &mut [f64],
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
            let out_row = &mut local_out[r_idx * n..(r_idx + 1) * n];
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
                            sum += local_with_halo[in_row_off + nj as usize]
                                * KERNEL[(ki + r_s) as usize][(kj + r_s) as usize];
                        }
                    }
                }
                out_row[j] = sum;
            }

            // Bulk vectorized inner region (WAJIB fill 0.0 sebelum += antar iterasi)
            if n > 2 * r {
                out_row[r..n - r].fill(0.0);
                for ki in -r_s..=r_s {
                    let ni_halo = (i_halo as isize + ki) as usize;
                    let in_row = &local_with_halo[ni_halo * n..(ni_halo + 1) * n];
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
                            sum += local_with_halo[in_row_off + nj as usize]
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
            let out_row = &mut local_out[r_idx * n..(r_idx + 1) * n];
            for j in 0..n {
                let mut sum = 0.0f64;
                for ki in -r_s..=r_s {
                    let ni_halo = (i_halo as isize + ki) as usize;
                    let in_row_off = ni_halo * n;
                    for kj in -r_s..=r_s {
                        let nj = j as isize + kj;
                        if nj >= 0 && nj < n_s {
                            sum += local_with_halo[in_row_off + nj as usize]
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
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let size = world.size();
    let rank = world.rank();

    let args: Vec<String> = std::env::args().collect();
    let n: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(4096);
    let iters: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(30);
    let r: usize = 2; // Radius halo 2 baris (kernel 5x5)

    // Distribusi baris dinamis
    let base_rows = n / size as usize;
    let rem_rows = n % size as usize;

    let mut row_counts = Vec::with_capacity(size as usize);
    let mut row_displs = Vec::with_capacity(size as usize);
    let mut sendcounts = Vec::with_capacity(size as usize);
    let mut displs = Vec::with_capacity(size as usize);

    let mut row_offset: usize = 0;
    for p in 0..(size as usize) {
        let rows = base_rows + if p < rem_rows { 1 } else { 0 };
        row_counts.push(rows as Count);
        row_displs.push(row_offset as Count);
        sendcounts.push((rows * n) as Count);
        displs.push((row_offset * n) as Count);
        row_offset += rows;
    }

    let local_rows = row_counts[rank as usize] as usize;
    let total_elems = n * n;

    let mut input = if rank == 0 {
        let mut mat = vec![0.0f64; total_elems];
        for i in 0..n {
            let row_off = i * n;
            for j in 0..n {
                mat[row_off + j] = ((i + j) % 10) as f64;
            }
        }
        pretouch_memory(&mut mat);
        mat
    } else {
        vec![]
    };

    let mut output = if rank == 0 {
        let mut mat = vec![0.0f64; total_elems];
        pretouch_memory(&mut mat);
        mat
    } else {
        vec![]
    };

    let mut local_with_halo = vec![0.0f64; (local_rows + 2 * r) * n];
    let mut local_out = vec![0.0f64; local_rows * n];
    pretouch_memory(&mut local_with_halo);
    pretouch_memory(&mut local_out);

    const TAG_UP: mpi::Tag = 101;
    const TAG_DOWN: mpi::Tag = 102;

    let root = world.process_at_rank(0);
    world.barrier();
    let start = Instant::now();

    // 1. Scatterv sekali di awal
    if rank == 0 {
        let partition_in = Partition::new(&input[..], sendcounts.as_slice(), displs.as_slice());
        root.scatter_varcount_into_root(
            &partition_in,
            &mut local_with_halo[r * n..(local_rows + r) * n],
        );
    } else {
        root.scatter_varcount_into(&mut local_with_halo[r * n..(local_rows + r) * n]);
    }
    let _ = &mut input;

    let mut compute_sec = 0.0f64;

    // 2. Loop iteratif ITERS kali: Halo Exchange + Komputasi Lokal
    for iter in 0..iters {
        {
            let (top_halo, rest) = local_with_halo.split_at_mut(r * n);
            let (inner_data, bottom_halo) = rest.split_at_mut(local_rows * n);

            let send_top = &inner_data[0..r * n];
            let send_bottom = &inner_data[(local_rows - r) * n..local_rows * n];

            scope(|s| {
                let mut guards = Vec::new();

                if rank > 0 {
                    let top_proc = world.process_at_rank(rank - 1);
                    guards.push(WaitGuard::from(
                        top_proc.immediate_send_with_tag(s, send_top, TAG_UP),
                    ));
                    guards.push(WaitGuard::from(
                        top_proc.immediate_receive_into_with_tag(s, top_halo, TAG_DOWN),
                    ));
                }

                if rank < size - 1 {
                    let bottom_proc = world.process_at_rank(rank + 1);
                    guards.push(WaitGuard::from(
                        bottom_proc.immediate_send_with_tag(s, send_bottom, TAG_DOWN),
                    ));
                    guards.push(WaitGuard::from(
                        bottom_proc.immediate_receive_into_with_tag(s, bottom_halo, TAG_UP),
                    ));
                }
            });
        }

        let comp_start = Instant::now();

        conv_2d_local_compute(&local_with_halo, &mut local_out, local_rows, n, r);

        if iter + 1 < iters {
            local_with_halo[r * n..(local_rows + r) * n].copy_from_slice(&local_out);
        }

        black_box(&local_out);
        compute_sec += comp_start.elapsed().as_secs_f64();
    }

    // 3. Gatherv sekali di akhir
    if rank == 0 {
        let mut partition_out =
            PartitionMut::new(&mut output[..], sendcounts.as_slice(), displs.as_slice());
        root.gather_varcount_into_root(&local_out[..], &mut partition_out);

        let elapsed = start.elapsed();
        black_box(&output);

        let mut checksum = 0.0f64;
        for &val in output.iter() {
            checksum += val;
        }
        black_box(checksum);

        let ms = elapsed.as_secs_f64() * 1000.0;
        let compute_ms = compute_sec * 1000.0;
        let comm_ms = (ms - compute_ms).max(0.0);
        println!(
            "Waktu Konvolusi (MPI Rust {} Proses, {} Iterasi): {:.3} ms (Comm: {:.3} ms, Compute: {:.3} ms)",
            size, iters, ms, comm_ms, compute_ms
        );
        println!("Checksum: {:.6}", checksum);
        println!(
            "[HASIL] Program: Konvolusi | Tipe: MPI Rust | P: {} | N: {} | Iters: {} | Waktu: {:.3} ms | Comm: {:.3} ms | Compute: {:.3} ms | Checksum: {:.6}",
            size, n, iters, ms, comm_ms, compute_ms, checksum
        );
    } else {
        root.gather_varcount_into(&local_out[..]);
    }
}

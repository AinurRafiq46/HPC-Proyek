use mpi::datatype::{Partition, PartitionMut};
use mpi::traits::*;
use mpi::Count;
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
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let size = world.size();
    let rank = world.rank();

    let n: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096);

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

    let mut a = if rank == 0 {
        let mut mat = vec![1.0f64; total_elems];
        pretouch_memory(&mut mat);
        mat
    } else {
        vec![]
    };
    let mut b = vec![2.0f64; total_elems];
    let mut c = if rank == 0 {
        let mut mat = vec![0.0f64; total_elems];
        pretouch_memory(&mut mat);
        mat
    } else {
        vec![]
    };

    let mut local_a = vec![0.0f64; local_rows * n];
    let mut local_c = vec![0.0f64; local_rows * n];
    pretouch_memory(&mut b);
    pretouch_memory(&mut local_a);
    pretouch_memory(&mut local_c);

    let root = world.process_at_rank(0);
    world.barrier();
    let start = Instant::now();

    // 1. Broadcast matriks B
    root.broadcast_into(&mut b[..]);

    // 2. Scatter baris matriks A
    if rank == 0 {
        let partition_a = Partition::new(&a[..], sendcounts.as_slice(), displs.as_slice());
        root.scatter_varcount_into_root(&partition_a, &mut local_a[..]);
    } else {
        root.scatter_varcount_into(&mut local_a[..]);
    }
    let _ = &mut a;

    // 3. Komputasi loop i-k-j lokal dengan cache-tiling
    let comp_start = Instant::now();
    matmul_ikj_local(&local_a, &b, &mut local_c, local_rows, n);
    black_box(&local_c);
    let comp_elapsed = comp_start.elapsed();

    // 4. Gather baris matriks C
    if rank == 0 {
        let mut partition_c =
            PartitionMut::new(&mut c[..], sendcounts.as_slice(), displs.as_slice());
        root.gather_varcount_into_root(&local_c[..], &mut partition_c);

        let elapsed = start.elapsed();
        black_box(&c);

        let mut checksum = 0.0f64;
        for &val in c.iter() {
            checksum += val;
        }
        black_box(checksum);

        let ms = elapsed.as_secs_f64() * 1000.0;
        let compute_ms = comp_elapsed.as_secs_f64() * 1000.0;
        let comm_ms = (ms - compute_ms).max(0.0);
        println!(
            "Waktu Matriks (MPI Rust {} Proses): {:.3} ms (Comm: {:.3} ms, Compute: {:.3} ms)",
            size, ms, comm_ms, compute_ms
        );
        println!("Checksum: {:.1}", checksum);
        println!(
            "[HASIL] Program: Matriks | Tipe: MPI Rust | P: {} | N: {} | Waktu: {:.3} ms | Comm: {:.3} ms | Compute: {:.3} ms | Checksum: {:.1}",
            size, n, ms, comm_ms, compute_ms, checksum
        );
    } else {
        root.gather_varcount_into(&local_c[..]);
    }
}

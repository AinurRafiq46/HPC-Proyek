use mpi::datatype::{Partition, PartitionMut};
use mpi::traits::*;
use mpi::Count;
use std::hint::black_box;
use std::time::Instant;

const BLOCK_SIZE: usize = 64;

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
    let base_rows = (n / size as usize) as Count;
    let rem_rows = (n % size as usize) as Count;

    let mut row_counts = Vec::with_capacity(size as usize);
    let mut row_displs = Vec::with_capacity(size as usize);
    let mut sendcounts = Vec::with_capacity(size as usize);
    let mut displs = Vec::with_capacity(size as usize);

    let mut row_offset: Count = 0;
    for p in 0..size {
        let rows = base_rows + if p < rem_rows { 1 } else { 0 };
        row_counts.push(rows);
        row_displs.push(row_offset);
        sendcounts.push(rows * n as Count);
        displs.push(row_offset * n as Count);
        row_offset += rows;
    }

    let local_rows = row_counts[rank as usize] as usize;

    let a = if rank == 0 {
        vec![1.0f64; n * n]
    } else {
        vec![]
    };
    let mut b = vec![2.0f64; n * n];
    let mut c = if rank == 0 {
        vec![0.0f64; n * n]
    } else {
        vec![]
    };

    let mut local_a = vec![0.0f64; local_rows * n];
    let mut local_c = vec![0.0f64; local_rows * n];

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

    // 3. Komputasi loop i-k-j lokal dengan cache-tiling
    let comp_start = Instant::now();
    #[cfg(feature = "explicitsimd")]
    {
        for ii in (0..local_rows).step_by(BLOCK_SIZE) {
            let i_end = (ii + BLOCK_SIZE).min(local_rows);
            for kk in (0..n).step_by(BLOCK_SIZE) {
                let k_end = (kk + BLOCK_SIZE).min(n);
                for jj in (0..n).step_by(BLOCK_SIZE) {
                    let j_end = (jj + BLOCK_SIZE).min(n);
                    for i in ii..i_end {
                        let (_, c_rest) = local_c.split_at_mut(i * n);
                        let c_tile = &mut c_rest[jj..j_end];
                        for k in kk..k_end {
                            let r = local_a[i * n + k];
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
        for ii in (0..local_rows).step_by(BLOCK_SIZE) {
            let i_end = (ii + BLOCK_SIZE).min(local_rows);
            for kk in (0..n).step_by(BLOCK_SIZE) {
                let k_end = (kk + BLOCK_SIZE).min(n);
                for jj in (0..n).step_by(BLOCK_SIZE) {
                    let j_end = (jj + BLOCK_SIZE).min(n);
                    for i in ii..i_end {
                        for k in kk..k_end {
                            let r = local_a[i * n + k];
                            for j in jj..j_end {
                                local_c[i * n + j] += r * b[k * n + j];
                            }
                        }
                    }
                }
            }
        }
    }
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
        let comm_ms = ms - compute_ms;
        println!(
            "Waktu Matriks (MPI Rust {} Proses): {:.2} ms (Comm: {:.2} ms, Compute: {:.2} ms)",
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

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

fn main() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let size = world.size();
    let rank = world.rank();

    let n: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(8192);
    let r: usize = 2; // Radius halo 2 baris (kernel 5x5)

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

    let input = if rank == 0 {
        let mut mat = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                mat[i * n + j] = ((i + j) % 10) as f64 * 1.0;
            }
        }
        mat
    } else {
        vec![]
    };

    let mut output = if rank == 0 {
        vec![0.0f64; n * n]
    } else {
        vec![]
    };

    let mut local_with_halo = vec![0.0f64; (local_rows + 2 * r) * n];
    let mut local_out = vec![0.0f64; local_rows * n];

    let root = world.process_at_rank(0);
    world.barrier();
    let start = Instant::now();

    // 1. Distribusi baris input ke tiap prosesor
    if rank == 0 {
        let partition_in = Partition::new(&input[..], sendcounts.as_slice(), displs.as_slice());
        root.scatter_varcount_into_root(
            &partition_in,
            &mut local_with_halo[r * n..(local_rows + r) * n],
        );
    } else {
        root.scatter_varcount_into(&mut local_with_halo[r * n..(local_rows + r) * n]);
    }

    // 2. Pertukaran baris batas (Halo Exchange) Non-Blocking
    let (top_halo, rest) = local_with_halo.split_at_mut(r * n);
    let (inner_data, bottom_halo) = rest.split_at_mut(local_rows * n);

    let send_top = &inner_data[0..r * n];
    let send_bottom = &inner_data[(local_rows - r) * n..local_rows * n];

    const TAG_UP: mpi::Tag = 101;
    const TAG_DOWN: mpi::Tag = 102;

    scope(|s| {
        let mut guards = Vec::new();

        if rank > 0 {
            let top_proc = world.process_at_rank(rank - 1);
            guards.push(WaitGuard::from(top_proc.immediate_send_with_tag(s, send_top, TAG_UP)));
            guards.push(WaitGuard::from(top_proc.immediate_receive_into_with_tag(s, top_halo, TAG_DOWN)));
        }

        if rank < size - 1 {
            let bottom_proc = world.process_at_rank(rank + 1);
            guards.push(WaitGuard::from(bottom_proc.immediate_send_with_tag(s, send_bottom, TAG_DOWN)));
            guards.push(WaitGuard::from(bottom_proc.immediate_receive_into_with_tag(s, bottom_halo, TAG_UP)));
        }
    });

    // 3. Komputasi Konvolusi 2D pada data lokal
    let comp_start = Instant::now();
    #[cfg(feature = "explicitsimd")]
    {
        for r_idx in 0..local_rows {
            let i_halo = r_idx + r;
            let (_, out_rest) = local_out.split_at_mut(r_idx * n);
            let out_row = &mut out_rest[0..n];

            // Left boundary
            for j in 0..r {
                let mut sum = 0.0f64;
                for ki in -(r as isize)..=(r as isize) {
                    let ni_halo = (i_halo as isize + ki) as usize;
                    for kj in -(r as isize)..=(r as isize) {
                        let nj = j as isize + kj;
                        if nj >= 0 && nj < n as isize {
                            sum += local_with_halo[ni_halo * n + nj as usize]
                                * KERNEL[(ki + r as isize) as usize][(kj + r as isize) as usize];
                        }
                    }
                }
                out_row[j] = sum;
            }

            // Bulk vectorized inner region
            for ki in -(r as isize)..=(r as isize) {
                let ni_halo = (i_halo as isize + ki) as usize;
                let in_row = &local_with_halo[ni_halo * n..(ni_halo + 1) * n];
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
                    let ni_halo = (i_halo as isize + ki) as usize;
                    for kj in -(r as isize)..=(r as isize) {
                        let nj = j as isize + kj;
                        if nj >= 0 && nj < n as isize {
                            sum += local_with_halo[ni_halo * n + nj as usize]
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
        for r_idx in 0..local_rows {
            let i_halo = r_idx + r;
            for j in 0..n {
                let mut sum = 0.0f64;
                for ki in -(r as isize)..=(r as isize) {
                    let ni_halo = (i_halo as isize + ki) as usize;
                    for kj in -(r as isize)..=(r as isize) {
                        let nj = j as isize + kj;
                        if nj >= 0 && nj < n as isize {
                            sum += local_with_halo[ni_halo * n + nj as usize]
                                * KERNEL[(ki + r as isize) as usize][(kj + r as isize) as usize];
                        }
                    }
                }
                local_out[r_idx * n + j] = sum;
            }
        }
    }
    black_box(&local_out);
    let comp_elapsed = comp_start.elapsed();

    // 4. Pengumpulan kembali hasil konvolusi ke root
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
        let compute_ms = comp_elapsed.as_secs_f64() * 1000.0;
        let comm_ms = ms - compute_ms;
        println!(
            "Waktu Konvolusi (MPI Rust {} Proses): {:.2} ms (Comm: {:.2} ms, Compute: {:.2} ms)",
            size, ms, comm_ms, compute_ms
        );
        println!("Checksum: {:.6}", checksum);
        println!(
            "[HASIL] Program: Konvolusi | Tipe: MPI Rust | P: {} | N: {} | Waktu: {:.3} ms | Comm: {:.3} ms | Compute: {:.3} ms | Checksum: {:.6}",
            size, n, ms, comm_ms, compute_ms, checksum
        );
    } else {
        root.gather_varcount_into(&local_out[..]);
    }
}

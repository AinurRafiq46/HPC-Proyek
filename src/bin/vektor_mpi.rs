use mpi::datatype::{Partition, PartitionMut};
use mpi::traits::*;
use mpi::Count;
use std::hint::black_box;
use std::time::Instant;

fn main() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let size = world.size();
    let rank = world.rank();

    let n: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(200_000_000);

    // Hitung pembagian chunk untuk setiap proses
    let base = (n / size as usize) as Count;
    let rem = (n % size as usize) as Count;

    let mut counts = Vec::with_capacity(size as usize);
    let mut displs = Vec::with_capacity(size as usize);
    let mut offset: Count = 0;
    for i in 0..size {
        let count = base + if i < rem { 1 } else { 0 };
        counts.push(count);
        displs.push(offset);
        offset += count;
    }

    let local_n = counts[rank as usize] as usize;

    let mut a = if rank == 0 {
        vec![1.0f64; n]
    } else {
        vec![]
    };
    let b = if rank == 0 {
        vec![2.0f64; n]
    } else {
        vec![]
    };

    let mut local_a = vec![0.0f64; local_n];
    let mut local_b = vec![0.0f64; local_n];

    let root = world.process_at_rank(0);
    world.barrier();
    let start = Instant::now();

    if rank == 0 {
        let partition_a = Partition::new(&a[..], counts.as_slice(), displs.as_slice());
        root.scatter_varcount_into_root(&partition_a, &mut local_a[..]);

        let partition_b = Partition::new(&b[..], counts.as_slice(), displs.as_slice());
        root.scatter_varcount_into_root(&partition_b, &mut local_b[..]);
    } else {
        root.scatter_varcount_into(&mut local_a[..]);
        root.scatter_varcount_into(&mut local_b[..]);
    }

    let comp_start = Instant::now();
    for i in 0..local_n {
        local_a[i] = local_a[i] + local_b[i];
    }
    black_box(&local_a);
    let comp_elapsed = comp_start.elapsed();

    if rank == 0 {
        let mut partition_c = PartitionMut::new(&mut a[..], counts.as_slice(), displs.as_slice());
        root.gather_varcount_into_root(&local_a[..], &mut partition_c);

        let elapsed = start.elapsed();
        black_box(&a);

        let mut checksum = 0.0f64;
        for &val in a.iter() {
            checksum += val;
        }
        black_box(checksum);

        let ms = elapsed.as_secs_f64() * 1000.0;
        let compute_ms = comp_elapsed.as_secs_f64() * 1000.0;
        let comm_ms = ms - compute_ms;
        println!(
            "Waktu Vektor (MPI Rust {} Proses): {:.2} ms (Comm: {:.2} ms, Compute: {:.2} ms)",
            size, ms, comm_ms, compute_ms
        );
        println!("Checksum: {:.1}", checksum);
        println!(
            "[HASIL] Program: Vektor | Tipe: MPI Rust | P: {} | N: {} | Waktu: {:.3} ms | Comm: {:.3} ms | Compute: {:.3} ms | Checksum: {:.1}",
            size, n, ms, comm_ms, compute_ms, checksum
        );
    } else {
        root.gather_varcount_into(&local_a[..]);
    }
}

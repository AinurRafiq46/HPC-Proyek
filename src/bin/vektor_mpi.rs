use mpi::datatype::{Partition, PartitionMut};
use mpi::traits::*;
use mpi::Count;
use std::hint::black_box;
use std::time::Instant;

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
    let base = n / size as usize;
    let rem = n % size as usize;

    let mut counts = Vec::with_capacity(size as usize);
    let mut displs = Vec::with_capacity(size as usize);
    let mut offset: usize = 0;
    for i in 0..(size as usize) {
        let count = base + if i < rem { 1 } else { 0 };
        counts.push(count as Count);
        displs.push(offset as Count);
        offset += count;
    }

    let local_n = counts[rank as usize] as usize;

    let mut a = if rank == 0 {
        let mut vec_a = vec![1.0f64; n];
        pretouch_memory(&mut vec_a);
        vec_a
    } else {
        vec![]
    };
    let mut b = if rank == 0 {
        let mut vec_b = vec![2.0f64; n];
        pretouch_memory(&mut vec_b);
        vec_b
    } else {
        vec![]
    };

    let mut local_a = vec![0.0f64; local_n];
    let mut local_b = vec![0.0f64; local_n];
    pretouch_memory(&mut local_a);
    pretouch_memory(&mut local_b);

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
    let _ = &mut b;

    let comp_start = Instant::now();
    for (la, &lb) in local_a.iter_mut().zip(local_b.iter()) {
        *la += lb;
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
        let comm_ms = (ms - compute_ms).max(0.0);
        println!(
            "Waktu Vektor (MPI Rust {} Proses): {:.3} ms (Comm: {:.3} ms, Compute: {:.3} ms)",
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

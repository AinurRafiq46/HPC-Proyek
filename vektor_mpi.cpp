#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <cstdlib>
#include <mpi.h>

using namespace std;

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int N = (argc > 1) ? atoi(argv[1]) : 200000000;

    // Hitung pembagian chunk untuk setiap proses
    vector<int> sendcounts(size);
    vector<int> displs(size);
    int base = N / size;
    int rem = N % size;
    int offset = 0;
    for (int i = 0; i < size; ++i) {
        sendcounts[i] = base + (i < rem ? 1 : 0);
        displs[i] = offset;
        offset += sendcounts[i];
    }

    int local_N = sendcounts[rank];

    vector<double> A, B;
    vector<double> local_A(local_N), local_B(local_N);

    if (rank == 0) {
        A.assign(N, 1.0);
        B.assign(N, 2.0);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto t_start = chrono::high_resolution_clock::now();

    // Distribusi data dengan MPI_Scatterv
    MPI_Scatterv(rank == 0 ? A.data() : nullptr, sendcounts.data(), displs.data(), MPI_DOUBLE,
                 local_A.data(), local_N, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(rank == 0 ? B.data() : nullptr, sendcounts.data(), displs.data(), MPI_DOUBLE,
                 local_B.data(), local_N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    auto t_comp_start = chrono::high_resolution_clock::now();

    for (int i = 0; i < local_N; ++i) {
        local_A[i] = local_A[i] + local_B[i];
    }

    auto t_comp_end = chrono::high_resolution_clock::now();

    // Kumpulkan kembali hasil komputasi dengan MPI_Gatherv (reuse A sebagai buffer hasil C untuk hemat RAM)
    MPI_Gatherv(local_A.data(), local_N, MPI_DOUBLE,
                rank == 0 ? A.data() : nullptr, sendcounts.data(), displs.data(), MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    auto t_end = chrono::high_resolution_clock::now();

    if (rank == 0) {
        double total_ms = chrono::duration<double, std::milli>(t_end - t_start).count();
        double compute_ms = chrono::duration<double, std::milli>(t_comp_end - t_comp_start).count();
        double comm_ms = total_ms - compute_ms;

        double checksum = 0.0;
        for (int i = 0; i < N; ++i) {
            checksum += A[i];
        }

        cout << "Waktu Vektor (MPI C++ " << size << " Proses): " << total_ms
             << " ms (Comm: " << comm_ms << " ms, Compute: " << compute_ms << " ms)\n";
        cout << fixed << setprecision(1);
        cout << "Checksum: " << checksum << "\n";
        cout << "[HASIL] Program: Vektor | Tipe: MPI C++ | P: " << size 
             << " | N: " << N << " | Waktu: " << total_ms
             << " ms | Comm: " << comm_ms << " ms | Compute: " << compute_ms
             << " ms | Checksum: " << checksum << "\n";
    }

    MPI_Finalize();
    return 0;
}

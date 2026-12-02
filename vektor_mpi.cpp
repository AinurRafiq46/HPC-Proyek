#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <algorithm>
#include <cstdlib>
#include <cstddef>
#include <mpi.h>

using namespace std;

inline void pretouch_memory(double* ptr, size_t len) {
    volatile double* vptr = ptr;
    for (size_t i = 0; i < len; i += 512) {
        vptr[i] = vptr[i];
    }
    if (len > 0) {
        vptr[len - 1] = vptr[len - 1];
    }
}

void vec_add_inplace(double* __restrict__ local_A, const double* __restrict__ local_B, size_t local_N) {
    for (size_t i = 0; i < local_N; ++i) {
        local_A[i] += local_B[i];
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const size_t N = (argc > 1) ? static_cast<size_t>(atoll(argv[1])) : 200000000ULL;

    // Hitung pembagian chunk untuk setiap proses
    vector<int> sendcounts(size);
    vector<int> displs(size);
    const size_t base = N / static_cast<size_t>(size);
    const size_t rem = N % static_cast<size_t>(size);
    size_t offset = 0;
    for (int i = 0; i < size; ++i) {
        const size_t cnt = base + (static_cast<size_t>(i) < rem ? 1 : 0);
        sendcounts[i] = static_cast<int>(cnt);
        displs[i] = static_cast<int>(offset);
        offset += cnt;
    }

    const size_t local_N = static_cast<size_t>(sendcounts[rank]);

    vector<double> A, B;
    vector<double> local_A(local_N, 0.0), local_B(local_N, 0.0);

    if (rank == 0) {
        A.assign(N, 1.0);
        B.assign(N, 2.0);
        pretouch_memory(A.data(), N);
        pretouch_memory(B.data(), N);
    }
    pretouch_memory(local_A.data(), local_N);
    pretouch_memory(local_B.data(), local_N);

    MPI_Barrier(MPI_COMM_WORLD);
    auto t_start = chrono::high_resolution_clock::now();

    // Distribusi data dengan MPI_Scatterv
    MPI_Scatterv(rank == 0 ? A.data() : nullptr, sendcounts.data(), displs.data(), MPI_DOUBLE,
                 local_A.data(), static_cast<int>(local_N), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(rank == 0 ? B.data() : nullptr, sendcounts.data(), displs.data(), MPI_DOUBLE,
                 local_B.data(), static_cast<int>(local_N), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    auto t_comp_start = chrono::high_resolution_clock::now();

    vec_add_inplace(local_A.data(), local_B.data(), local_N);

    auto t_comp_end = chrono::high_resolution_clock::now();

    // Kumpulkan kembali hasil komputasi dengan MPI_Gatherv (reuse A sebagai buffer hasil C untuk hemat RAM)
    MPI_Gatherv(local_A.data(), static_cast<int>(local_N), MPI_DOUBLE,
                rank == 0 ? A.data() : nullptr, sendcounts.data(), displs.data(), MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    auto t_end = chrono::high_resolution_clock::now();

    if (rank == 0) {
        double total_ms = chrono::duration<double, std::milli>(t_end - t_start).count();
        double compute_ms = chrono::duration<double, std::milli>(t_comp_end - t_comp_start).count();
        double comm_ms = max(0.0, total_ms - compute_ms);

        double checksum = 0.0;
        for (size_t i = 0; i < N; ++i) {
            checksum += A[i];
        }

        cout << fixed << setprecision(3);
        cout << "Waktu Vektor (MPI C++ " << size << " Proses): " << total_ms
             << " ms (Comm: " << comm_ms << " ms, Compute: " << compute_ms << " ms)\n";
        cout << fixed << setprecision(1);
        cout << "Checksum: " << checksum << "\n";
        cout << "[HASIL] Program: Vektor | Tipe: MPI C++ | P: " << size
             << " | N: " << N << " | Waktu: " << setprecision(3) << total_ms
             << " ms | Comm: " << comm_ms << " ms | Compute: " << compute_ms
             << " ms | Checksum: " << setprecision(1) << checksum << "\n";
    }

    MPI_Finalize();
    return 0;
}

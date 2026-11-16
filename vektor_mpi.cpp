#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <mpi.h>

using namespace std;

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int N = 200000000;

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

    vector<double> A, B, C;
    vector<double> local_A(local_N), local_B(local_N), local_C(local_N, 0.0);

    if (rank == 0) {
        A.assign(N, 1.0);
        B.assign(N, 2.0);
        C.resize(N, 0.0);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = chrono::high_resolution_clock::now();

    // Distribusi data dengan MPI_Scatterv
    MPI_Scatterv(rank == 0 ? A.data() : nullptr, sendcounts.data(), displs.data(), MPI_DOUBLE,
                 local_A.data(), local_N, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(rank == 0 ? B.data() : nullptr, sendcounts.data(), displs.data(), MPI_DOUBLE,
                 local_B.data(), local_N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    for (int i = 0; i < local_N; ++i) {
        local_C[i] = local_A[i] + local_B[i];
    }

    // Kumpulkan kembali hasil komputasi dengan MPI_Gatherv
    MPI_Gatherv(local_C.data(), local_N, MPI_DOUBLE,
                rank == 0 ? C.data() : nullptr, sendcounts.data(), displs.data(), MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    auto end = chrono::high_resolution_clock::now();

    if (rank == 0) {
        chrono::duration<double, std::milli> duration = end - start;
        double checksum = 0.0;
        for (int i = 0; i < N; ++i) {
            checksum += C[i];
        }

        cout << "Waktu Vektor (MPI C++ " << size << " Proses): " << duration.count() << " ms\n";
        cout << fixed << setprecision(1);
        cout << "Checksum: " << checksum << "\n";
        cout << "[HASIL] Program: Vektor | Tipe: MPI C++ | P: " << size 
             << " | N: " << N << " | Waktu: " << duration.count() << " ms | Checksum: " << checksum << "\n";
    }

    MPI_Finalize();
    return 0;
}

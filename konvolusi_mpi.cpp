#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <mpi.h>

using namespace std;

// Kernel Gaussian / Binomial 5x5 ternormalisasi
const double KERNEL[5][5] = {
    {1.0 / 256.0,  4.0 / 256.0,  6.0 / 256.0,  4.0 / 256.0, 1.0 / 256.0},
    {4.0 / 256.0, 16.0 / 256.0, 24.0 / 256.0, 16.0 / 256.0, 4.0 / 256.0},
    {6.0 / 256.0, 24.0 / 256.0, 36.0 / 256.0, 24.0 / 256.0, 6.0 / 256.0},
    {4.0 / 256.0, 16.0 / 256.0, 24.0 / 256.0, 16.0 / 256.0, 4.0 / 256.0},
    {1.0 / 256.0,  4.0 / 256.0,  6.0 / 256.0,  4.0 / 256.0, 1.0 / 256.0}
};

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int N = 4096;
    const int R = 2; // Radius halo = 2 baris (kernel 5x5)

    // Distribusi baris dinamis untuk mendukung berapapun jumlah proses p
    vector<int> row_counts(size);
    vector<int> row_displs(size);
    vector<int> sendcounts(size);
    vector<int> displs(size);

    int base_rows = N / size;
    int rem_rows = N % size;
    int row_offset = 0;

    for (int p = 0; p < size; ++p) {
        row_counts[p] = base_rows + (p < rem_rows ? 1 : 0);
        row_displs[p] = row_offset;
        sendcounts[p] = row_counts[p] * N;
        displs[p] = row_displs[p] * N;
        row_offset += row_counts[p];
    }

    int local_rows = row_counts[rank];

    vector<double> input, output;
    if (rank == 0) {
        input.resize(N * N);
        output.resize(N * N, 0.0);
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                input[i * N + j] = ((i + j) % 10) * 1.0;
            }
        }
    }

    // Alokasi buffer lokal dengan penambahan halo baris atas dan bawah (total local_rows + 2*R)
    vector<double> local_with_halo((local_rows + 2 * R) * N, 0.0);
    vector<double> local_out(local_rows * N, 0.0);

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = chrono::high_resolution_clock::now();

    // 1. Distribusi baris input ke tiap prosesor (disimpan mulai offset R*N)
    MPI_Scatterv(rank == 0 ? input.data() : nullptr, sendcounts.data(), displs.data(), MPI_DOUBLE,
                 &local_with_halo[R * N], local_rows * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // 2. Pertukaran baris batas (Halo/Ghost Rows) secara Non-Blocking (MPI_Isend & MPI_Irecv)
    int top_rank = (rank > 0) ? rank - 1 : MPI_PROC_NULL;
    int bottom_rank = (rank < size - 1) ? rank + 1 : MPI_PROC_NULL;

    const int TAG_UP = 101;
    const int TAG_DOWN = 102;
    MPI_Request reqs[4];

    // Kirim baris atas ke top neighbor, terima ke ghost bawah neighbor
    MPI_Isend(&local_with_halo[R * N], R * N, MPI_DOUBLE, top_rank, TAG_UP, MPI_COMM_WORLD, &reqs[0]);
    MPI_Irecv(&local_with_halo[0],     R * N, MPI_DOUBLE, top_rank, TAG_DOWN, MPI_COMM_WORLD, &reqs[1]);

    // Kirim baris bawah ke bottom neighbor, terima ke ghost atas neighbor
    MPI_Isend(&local_with_halo[local_rows * N], R * N, MPI_DOUBLE, bottom_rank, TAG_DOWN, MPI_COMM_WORLD, &reqs[2]);
    MPI_Irecv(&local_with_halo[(local_rows + R) * N], R * N, MPI_DOUBLE, bottom_rank, TAG_UP, MPI_COMM_WORLD, &reqs[3]);

    MPI_Waitall(4, reqs, MPI_STATUSES_IGNORE);

    // 3. Komputasi Konvolusi 2D pada data lokal
    for (int r = 0; r < local_rows; ++r) {
        int i_halo = r + R;
        for (int j = 0; j < N; ++j) {
            double sum = 0.0;
            for (int ki = -R; ki <= R; ++ki) {
                int ni_halo = i_halo + ki;
                for (int kj = -R; kj <= R; ++kj) {
                    int nj = j + kj;
                    if (nj >= 0 && nj < N) {
                        sum += local_with_halo[ni_halo * N + nj] * KERNEL[ki + R][kj + R];
                    }
                }
            }
            local_out[r * N + j] = sum;
        }
    }

    // 4. Kumpulkan kembali hasil konvolusi dari tiap proses menggunakan MPI_Gatherv
    MPI_Gatherv(local_out.data(), local_rows * N, MPI_DOUBLE,
                rank == 0 ? output.data() : nullptr, sendcounts.data(), displs.data(), MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    auto end = chrono::high_resolution_clock::now();

    if (rank == 0) {
        chrono::duration<double, std::milli> duration = end - start;
        double checksum = 0.0;
        for (int i = 0; i < N * N; ++i) {
            checksum += output[i];
        }

        cout << "Waktu Konvolusi (MPI C++ " << size << " Proses): " << duration.count() << " ms\n";
        cout << fixed << setprecision(6);
        cout << "Checksum: " << checksum << "\n";
        cout << "[HASIL] Program: Konvolusi | Tipe: MPI C++ | P: " << size
             << " | N: " << N << " | Waktu: " << duration.count() << " ms | Checksum: " << checksum << "\n";
    }

    MPI_Finalize();
    return 0;
}

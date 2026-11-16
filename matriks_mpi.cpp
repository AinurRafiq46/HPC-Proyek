#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <mpi.h>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

using namespace std;

void matmul_ikj_local(const double* local_A, const double* B, double* local_C, int local_rows, int N) {
#if defined(EXPLICIT_SIMD) && defined(__AVX2__)
    for (int i = 0; i < local_rows; ++i) {
        for (int k = 0; k < N; ++k) {
            __m256d r = _mm256_set1_pd(local_A[i * N + k]);
            int j = 0;
            for (; j <= N - 4; j += 4) {
                __m256d c_val = _mm256_loadu_pd(&local_C[i * N + j]);
                __m256d b_val = _mm256_loadu_pd(&B[k * N + j]);
                c_val = _mm256_fmadd_pd(r, b_val, c_val);
                _mm256_storeu_pd(&local_C[i * N + j], c_val);
            }
            for (; j < N; ++j) {
                local_C[i * N + j] += local_A[i * N + k] * B[k * N + j];
            }
        }
    }
#elif defined(EXPLICIT_SIMD) && defined(__ARM_NEON)
    for (int i = 0; i < local_rows; ++i) {
        for (int k = 0; k < N; ++k) {
            float64x2_t r = vdupq_n_f64(local_A[i * N + k]);
            int j = 0;
            for (; j <= N - 4; j += 4) {
                float64x2_t c0 = vld1q_f64(&local_C[i * N + j]);
                float64x2_t b0 = vld1q_f64(&B[k * N + j]);
                c0 = vfmaq_f64(c0, r, b0);
                vst1q_f64(&local_C[i * N + j], c0);

                float64x2_t c1 = vld1q_f64(&local_C[i * N + j + 2]);
                float64x2_t b1 = vld1q_f64(&B[k * N + j + 2]);
                c1 = vfmaq_f64(c1, r, b1);
                vst1q_f64(&local_C[i * N + j + 2], c1);
            }
            for (; j < N; ++j) {
                local_C[i * N + j] += local_A[i * N + k] * B[k * N + j];
            }
        }
    }
#else
    for (int i = 0; i < local_rows; ++i) {
        for (int k = 0; k < N; ++k) {
            double r = local_A[i * N + k];
            for (int j = 0; j < N; ++j) {
                local_C[i * N + j] += r * B[k * N + j];
            }
        }
    }
#endif
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int N = 2048;

    // Distribusi baris dinamis untuk berapapun jumlah proses p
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

    vector<double> A, B(N * N, 2.0), C;
    vector<double> local_A(local_rows * N);
    vector<double> local_C(local_rows * N, 0.0);

    if (rank == 0) {
        A.assign(N * N, 1.0);
        C.assign(N * N, 0.0);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = chrono::high_resolution_clock::now();

    // Broadcast matriks B ke seluruh prosesor
    MPI_Bcast(B.data(), N * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Distribusikan baris-baris matriks A menggunakan MPI_Scatterv
    MPI_Scatterv(rank == 0 ? A.data() : nullptr, sendcounts.data(), displs.data(), MPI_DOUBLE,
                 local_A.data(), local_rows * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Komputasi perkalian matriks lokal dengan loop i-k-j
    matmul_ikj_local(local_A.data(), B.data(), local_C.data(), local_rows, N);

    // Kumpulkan kembali hasil komputasi menggunakan MPI_Gatherv
    MPI_Gatherv(local_C.data(), local_rows * N, MPI_DOUBLE,
                rank == 0 ? C.data() : nullptr, sendcounts.data(), displs.data(), MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    auto end = chrono::high_resolution_clock::now();

    if (rank == 0) {
        chrono::duration<double, std::milli> duration = end - start;
        double checksum = 0.0;
        for (int i = 0; i < N * N; ++i) {
            checksum += C[i];
        }

        cout << "Waktu Matriks (MPI C++ " << size << " Proses): " << duration.count() << " ms\n";
        cout << fixed << setprecision(1);
        cout << "Checksum: " << checksum << "\n";
        cout << "[HASIL] Program: Matriks | Tipe: MPI C++ | P: " << size
             << " | N: " << N << " | Waktu: " << duration.count() << " ms | Checksum: " << checksum << "\n";
    }

    MPI_Finalize();
    return 0;
}

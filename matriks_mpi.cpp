#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <algorithm>
#include <cstdlib>
#include <mpi.h>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

using namespace std;

constexpr int BLOCK_SIZE = 64;

void matmul_ikj_local(const double* __restrict__ local_A, const double* __restrict__ B,
                      double* __restrict__ local_C, int local_rows, int N) {
#if defined(EXPLICIT_SIMD) && defined(__AVX2__)
    for (int ii = 0; ii < local_rows; ii += BLOCK_SIZE) {
        int i_end = min(ii + BLOCK_SIZE, local_rows);
        for (int kk = 0; kk < N; kk += BLOCK_SIZE) {
            int k_end = min(kk + BLOCK_SIZE, N);
            for (int jj = 0; jj < N; jj += BLOCK_SIZE) {
                int j_end = min(jj + BLOCK_SIZE, N);
                for (int i = ii; i < i_end; ++i) {
                    const size_t i_off = static_cast<size_t>(i) * N;
                    for (int k = kk; k < k_end; ++k) {
                        const size_t k_off = static_cast<size_t>(k) * N;
                        __m256d r = _mm256_set1_pd(local_A[i_off + k]);
                        int j = jj;
                        for (; j <= j_end - 8; j += 8) {
                            __m256d c0 = _mm256_loadu_pd(&local_C[i_off + j]);
                            __m256d b0 = _mm256_loadu_pd(&B[k_off + j]);
                            c0 = _mm256_fmadd_pd(r, b0, c0);
                            _mm256_storeu_pd(&local_C[i_off + j], c0);

                            __m256d c1 = _mm256_loadu_pd(&local_C[i_off + j + 4]);
                            __m256d b1 = _mm256_loadu_pd(&B[k_off + j + 4]);
                            c1 = _mm256_fmadd_pd(r, b1, c1);
                            _mm256_storeu_pd(&local_C[i_off + j + 4], c1);
                        }
                        for (; j <= j_end - 4; j += 4) {
                            __m256d c_val = _mm256_loadu_pd(&local_C[i_off + j]);
                            __m256d b_val = _mm256_loadu_pd(&B[k_off + j]);
                            c_val = _mm256_fmadd_pd(r, b_val, c_val);
                            _mm256_storeu_pd(&local_C[i_off + j], c_val);
                        }
                        const double r_scalar = local_A[i_off + k];
                        for (; j < j_end; ++j) {
                            local_C[i_off + j] += r_scalar * B[k_off + j];
                        }
                    }
                }
            }
        }
    }
#elif defined(EXPLICIT_SIMD) && defined(__ARM_NEON)
    for (int ii = 0; ii < local_rows; ii += BLOCK_SIZE) {
        int i_end = min(ii + BLOCK_SIZE, local_rows);
        for (int kk = 0; kk < N; kk += BLOCK_SIZE) {
            int k_end = min(kk + BLOCK_SIZE, N);
            for (int jj = 0; jj < N; jj += BLOCK_SIZE) {
                int j_end = min(jj + BLOCK_SIZE, N);
                for (int i = ii; i < i_end; ++i) {
                    const size_t i_off = static_cast<size_t>(i) * N;
                    for (int k = kk; k < k_end; ++k) {
                        const size_t k_off = static_cast<size_t>(k) * N;
                        float64x2_t r = vdupq_n_f64(local_A[i_off + k]);
                        int j = jj;
                        for (; j <= j_end - 4; j += 4) {
                            float64x2_t c0 = vld1q_f64(&local_C[i_off + j]);
                            float64x2_t b0 = vld1q_f64(&B[k_off + j]);
                            c0 = vfmaq_f64(c0, r, b0);
                            vst1q_f64(&local_C[i_off + j], c0);

                            float64x2_t c1 = vld1q_f64(&local_C[i_off + j + 2]);
                            float64x2_t b1 = vld1q_f64(&B[k_off + j + 2]);
                            c1 = vfmaq_f64(c1, r, b1);
                            vst1q_f64(&local_C[i_off + j + 2], c1);
                        }
                        const double r_scalar = local_A[i_off + k];
                        for (; j < j_end; ++j) {
                            local_C[i_off + j] += r_scalar * B[k_off + j];
                        }
                    }
                }
            }
        }
    }
#else
    for (int ii = 0; ii < local_rows; ii += BLOCK_SIZE) {
        int i_end = min(ii + BLOCK_SIZE, local_rows);
        for (int kk = 0; kk < N; kk += BLOCK_SIZE) {
            int k_end = min(kk + BLOCK_SIZE, N);
            for (int jj = 0; jj < N; jj += BLOCK_SIZE) {
                int j_end = min(jj + BLOCK_SIZE, N);
                for (int i = ii; i < i_end; ++i) {
                    const size_t i_off = static_cast<size_t>(i) * N;
                    for (int k = kk; k < k_end; ++k) {
                        const size_t k_off = static_cast<size_t>(k) * N;
                        double r = local_A[i_off + k];
                        for (int j = jj; j < j_end; ++j) {
                            local_C[i_off + j] += r * B[k_off + j];
                        }
                    }
                }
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

    const int N = (argc > 1) ? atoi(argv[1]) : 4096;
    const size_t total_elems = static_cast<size_t>(N) * N;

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

    vector<double> A, B(total_elems, 2.0), C;
    vector<double> local_A(static_cast<size_t>(local_rows) * N);
    vector<double> local_C(static_cast<size_t>(local_rows) * N, 0.0);

    if (rank == 0) {
        A.assign(total_elems, 1.0);
        C.assign(total_elems, 0.0);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto t_start = chrono::high_resolution_clock::now();

    // Fase Komunikasi 1: Broadcast B dan Scatter baris A
    MPI_Bcast(B.data(), static_cast<int>(total_elems), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(rank == 0 ? A.data() : nullptr, sendcounts.data(), displs.data(), MPI_DOUBLE,
                 local_A.data(), local_rows * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    auto t_comp_start = chrono::high_resolution_clock::now();

    // Fase Komputasi: Perkalian matriks lokal dengan cache-tiling i-k-j
    matmul_ikj_local(local_A.data(), B.data(), local_C.data(), local_rows, N);

    auto t_comp_end = chrono::high_resolution_clock::now();

    // Fase Komunikasi 2: Gather hasil lokal ke root
    MPI_Gatherv(local_C.data(), local_rows * N, MPI_DOUBLE,
                rank == 0 ? C.data() : nullptr, sendcounts.data(), displs.data(), MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    auto t_end = chrono::high_resolution_clock::now();

    if (rank == 0) {
        double total_ms = chrono::duration<double, std::milli>(t_end - t_start).count();
        double compute_ms = chrono::duration<double, std::milli>(t_comp_end - t_comp_start).count();
        double comm_ms = total_ms - compute_ms;

        double checksum = 0.0;
        for (size_t i = 0; i < total_elems; ++i) {
            checksum += C[i];
        }

        cout << "Waktu Matriks (MPI C++ " << size << " Proses): " << total_ms
             << " ms (Comm: " << comm_ms << " ms, Compute: " << compute_ms << " ms)\n";
        cout << fixed << setprecision(1);
        cout << "Checksum: " << checksum << "\n";
        cout << "[HASIL] Program: Matriks | Tipe: MPI C++ | P: " << size
             << " | N: " << N << " | Waktu: " << total_ms
             << " ms | Comm: " << comm_ms << " ms | Compute: " << compute_ms
             << " ms | Checksum: " << checksum << "\n";
    }

    MPI_Finalize();
    return 0;
}

#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <algorithm>
#include <cstdlib>
#include <cstddef>
#include <mpi.h>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

using namespace std;

constexpr size_t BLOCK_SIZE = 64;

inline void pretouch_memory(double* ptr, size_t len) {
    volatile double* vptr = ptr;
    for (size_t i = 0; i < len; i += 512) {
        vptr[i] = vptr[i];
    }
    if (len > 0) {
        vptr[len - 1] = vptr[len - 1];
    }
}

void matmul_ikj_local(const double* __restrict__ local_A, const double* __restrict__ B,
                      double* __restrict__ local_C, size_t local_rows, size_t N) {
#if defined(EXPLICIT_SIMD) && defined(__AVX2__)
    for (size_t ii = 0; ii < local_rows; ii += BLOCK_SIZE) {
        const size_t i_end = min(ii + BLOCK_SIZE, local_rows);
        for (size_t kk = 0; kk < N; kk += BLOCK_SIZE) {
            const size_t k_end = min(kk + BLOCK_SIZE, N);
            for (size_t jj = 0; jj < N; jj += BLOCK_SIZE) {
                const size_t j_end = min(jj + BLOCK_SIZE, N);
                for (size_t i = ii; i < i_end; ++i) {
                    double* __restrict__ c_row = &local_C[i * N];
                    const double* __restrict__ a_row = &local_A[i * N];
                    for (size_t k = kk; k < k_end; ++k) {
                        const double* __restrict__ b_row = &B[k * N];
                        const double r_scalar = a_row[k];
                        const __m256d r = _mm256_set1_pd(r_scalar);
                        size_t j = jj;
                        for (; j + 16 <= j_end; j += 16) {
                            __m256d c0 = _mm256_loadu_pd(&c_row[j]);
                            __m256d b0 = _mm256_loadu_pd(&b_row[j]);
                            c0 = _mm256_fmadd_pd(r, b0, c0);
                            _mm256_storeu_pd(&c_row[j], c0);

                            __m256d c1 = _mm256_loadu_pd(&c_row[j + 4]);
                            __m256d b1 = _mm256_loadu_pd(&b_row[j + 4]);
                            c1 = _mm256_fmadd_pd(r, b1, c1);
                            _mm256_storeu_pd(&c_row[j + 4], c1);

                            __m256d c2 = _mm256_loadu_pd(&c_row[j + 8]);
                            __m256d b2 = _mm256_loadu_pd(&b_row[j + 8]);
                            c2 = _mm256_fmadd_pd(r, b2, c2);
                            _mm256_storeu_pd(&c_row[j + 8], c2);

                            __m256d c3 = _mm256_loadu_pd(&c_row[j + 12]);
                            __m256d b3 = _mm256_loadu_pd(&b_row[j + 12]);
                            c3 = _mm256_fmadd_pd(r, b3, c3);
                            _mm256_storeu_pd(&c_row[j + 12], c3);
                        }
                        for (; j + 4 <= j_end; j += 4) {
                            __m256d c_val = _mm256_loadu_pd(&c_row[j]);
                            __m256d b_val = _mm256_loadu_pd(&b_row[j]);
                            c_val = _mm256_fmadd_pd(r, b_val, c_val);
                            _mm256_storeu_pd(&c_row[j], c_val);
                        }
                        for (; j < j_end; ++j) {
                            c_row[j] += r_scalar * b_row[j];
                        }
                    }
                }
            }
        }
    }
#elif defined(EXPLICIT_SIMD) && defined(__ARM_NEON)
    for (size_t ii = 0; ii < local_rows; ii += BLOCK_SIZE) {
        const size_t i_end = min(ii + BLOCK_SIZE, local_rows);
        for (size_t kk = 0; kk < N; kk += BLOCK_SIZE) {
            const size_t k_end = min(kk + BLOCK_SIZE, N);
            for (size_t jj = 0; jj < N; jj += BLOCK_SIZE) {
                const size_t j_end = min(jj + BLOCK_SIZE, N);
                for (size_t i = ii; i < i_end; ++i) {
                    double* __restrict__ c_row = &local_C[i * N];
                    const double* __restrict__ a_row = &local_A[i * N];
                    for (size_t k = kk; k < k_end; ++k) {
                        const double* __restrict__ b_row = &B[k * N];
                        const double r_scalar = a_row[k];
                        const float64x2_t r = vdupq_n_f64(r_scalar);
                        size_t j = jj;
                        for (; j + 8 <= j_end; j += 8) {
                            float64x2_t c0 = vld1q_f64(&c_row[j]);
                            float64x2_t b0 = vld1q_f64(&b_row[j]);
                            c0 = vfmaq_f64(c0, r, b0);
                            vst1q_f64(&c_row[j], c0);

                            float64x2_t c1 = vld1q_f64(&c_row[j + 2]);
                            float64x2_t b1 = vld1q_f64(&b_row[j + 2]);
                            c1 = vfmaq_f64(c1, r, b1);
                            vst1q_f64(&c_row[j + 2], c1);

                            float64x2_t c2 = vld1q_f64(&c_row[j + 4]);
                            float64x2_t b2 = vld1q_f64(&b_row[j + 4]);
                            c2 = vfmaq_f64(c2, r, b2);
                            vst1q_f64(&c_row[j + 4], c2);

                            float64x2_t c3 = vld1q_f64(&c_row[j + 6]);
                            float64x2_t b3 = vld1q_f64(&b_row[j + 6]);
                            c3 = vfmaq_f64(c3, r, b3);
                            vst1q_f64(&c_row[j + 6], c3);
                        }
                        for (; j + 2 <= j_end; j += 2) {
                            float64x2_t c_val = vld1q_f64(&c_row[j]);
                            float64x2_t b_val = vld1q_f64(&b_row[j]);
                            c_val = vfmaq_f64(c_val, r, b_val);
                            vst1q_f64(&c_row[j], c_val);
                        }
                        for (; j < j_end; ++j) {
                            c_row[j] += r_scalar * b_row[j];
                        }
                    }
                }
            }
        }
    }
#else
    for (size_t ii = 0; ii < local_rows; ii += BLOCK_SIZE) {
        const size_t i_end = min(ii + BLOCK_SIZE, local_rows);
        for (size_t kk = 0; kk < N; kk += BLOCK_SIZE) {
            const size_t k_end = min(kk + BLOCK_SIZE, N);
            for (size_t jj = 0; jj < N; jj += BLOCK_SIZE) {
                const size_t j_end = min(jj + BLOCK_SIZE, N);
                for (size_t i = ii; i < i_end; ++i) {
                    double* __restrict__ c_row = &local_C[i * N];
                    const double* __restrict__ a_row = &local_A[i * N];
                    for (size_t k = kk; k < k_end; ++k) {
                        const double* __restrict__ b_row = &B[k * N];
                        const double r = a_row[k];
                        for (size_t j = jj; j < j_end; ++j) {
                            c_row[j] += r * b_row[j];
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

    const size_t N = (argc > 1) ? static_cast<size_t>(atoll(argv[1])) : 4096;
    const size_t total_elems = N * N;

    // Distribusi baris dinamis untuk berapapun jumlah proses p
    vector<int> row_counts(size);
    vector<int> row_displs(size);
    vector<int> sendcounts(size);
    vector<int> displs(size);

    const size_t base_rows = N / static_cast<size_t>(size);
    const size_t rem_rows = N % static_cast<size_t>(size);
    size_t row_offset = 0;

    for (int p = 0; p < size; ++p) {
        const size_t rows = base_rows + (static_cast<size_t>(p) < rem_rows ? 1 : 0);
        row_counts[p] = static_cast<int>(rows);
        row_displs[p] = static_cast<int>(row_offset);
        sendcounts[p] = static_cast<int>(rows * N);
        displs[p] = static_cast<int>(row_offset * N);
        row_offset += rows;
    }

    const size_t local_rows = static_cast<size_t>(row_counts[rank]);
    const size_t local_elems = local_rows * N;

    vector<double> A, B(total_elems, 2.0), C;
    vector<double> local_A(local_elems, 0.0);
    vector<double> local_C(local_elems, 0.0);

    if (rank == 0) {
        A.assign(total_elems, 1.0);
        C.assign(total_elems, 0.0);
        pretouch_memory(A.data(), total_elems);
        pretouch_memory(C.data(), total_elems);
    }
    pretouch_memory(B.data(), total_elems);
    pretouch_memory(local_A.data(), local_elems);
    pretouch_memory(local_C.data(), local_elems);

    MPI_Barrier(MPI_COMM_WORLD);
    auto t_start = chrono::high_resolution_clock::now();

    // Fase Komunikasi 1: Broadcast B dan Scatter baris A
    MPI_Bcast(B.data(), static_cast<int>(total_elems), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(rank == 0 ? A.data() : nullptr, sendcounts.data(), displs.data(), MPI_DOUBLE,
                 local_A.data(), static_cast<int>(local_elems), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    auto t_comp_start = chrono::high_resolution_clock::now();

    // Fase Komputasi: Perkalian matriks lokal dengan cache-tiling i-k-j
    matmul_ikj_local(local_A.data(), B.data(), local_C.data(), local_rows, N);

    auto t_comp_end = chrono::high_resolution_clock::now();

    // Fase Komunikasi 2: Gather hasil lokal ke root
    MPI_Gatherv(local_C.data(), static_cast<int>(local_elems), MPI_DOUBLE,
                rank == 0 ? C.data() : nullptr, sendcounts.data(), displs.data(), MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    auto t_end = chrono::high_resolution_clock::now();

    if (rank == 0) {
        double total_ms = chrono::duration<double, std::milli>(t_end - t_start).count();
        double compute_ms = chrono::duration<double, std::milli>(t_comp_end - t_comp_start).count();
        double comm_ms = max(0.0, total_ms - compute_ms);

        double checksum = 0.0;
        for (size_t i = 0; i < total_elems; ++i) {
            checksum += C[i];
        }

        cout << fixed << setprecision(3);
        cout << "Waktu Matriks (MPI C++ " << size << " Proses): " << total_ms
             << " ms (Comm: " << comm_ms << " ms, Compute: " << compute_ms << " ms)\n";
        cout << fixed << setprecision(1);
        cout << "Checksum: " << checksum << "\n";
        cout << "[HASIL] Program: Matriks | Tipe: MPI C++ | P: " << size
             << " | N: " << N << " | Waktu: " << setprecision(3) << total_ms
             << " ms | Comm: " << comm_ms << " ms | Compute: " << compute_ms
             << " ms | Checksum: " << setprecision(1) << checksum << "\n";
    }

    MPI_Finalize();
    return 0;
}

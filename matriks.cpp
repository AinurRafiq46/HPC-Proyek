#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <algorithm>
#include <cstdlib>
#include <cstddef>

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

inline void matmul_ikj(const double* __restrict__ A, const double* __restrict__ B,
                       double* __restrict__ C, size_t N) {
    matmul_ikj_local(A, B, C, N, N);
}

int main(int argc, char** argv) {
    const size_t N = (argc > 1) ? static_cast<size_t>(atoll(argv[1])) : 4096;
    const size_t total_elems = N * N;
    vector<double> A(total_elems, 1.0), B(total_elems, 2.0), C(total_elems, 0.0);

    // Pre-touch seluruh halaman memori sebelum timer dimulai
    pretouch_memory(A.data(), total_elems);
    pretouch_memory(B.data(), total_elems);
    pretouch_memory(C.data(), total_elems);

    auto start = chrono::high_resolution_clock::now();

    matmul_ikj(A.data(), B.data(), C.data(), N);

    auto end = chrono::high_resolution_clock::now();
    double total_ms = chrono::duration<double, std::milli>(end - start).count();

    double checksum = 0.0;
    for (size_t i = 0; i < total_elems; ++i) {
        checksum += C[i];
    }

    cout << fixed << setprecision(3);
    cout << "Waktu Matriks (Sekuensial C++): " << total_ms << " ms\n";
    cout << fixed << setprecision(1);
    cout << "Checksum: " << checksum << "\n";
    cout << "[HASIL] Program: Matriks | Tipe: Sekuensial C++ | N: " << N
         << " | Waktu: " << setprecision(3) << total_ms
         << " ms | Comm: 0.000 ms | Compute: " << total_ms
         << " ms | Checksum: " << setprecision(1) << checksum << "\n";

    return 0;
}

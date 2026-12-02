#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <algorithm>
#include <cstdlib>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

using namespace std;

constexpr int BLOCK_SIZE = 64;

void matmul_ikj(const double* __restrict__ A, const double* __restrict__ B, double* __restrict__ C, int N) {
#if defined(EXPLICIT_SIMD) && defined(__AVX2__)
    for (int ii = 0; ii < N; ii += BLOCK_SIZE) {
        int i_end = min(ii + BLOCK_SIZE, N);
        for (int kk = 0; kk < N; kk += BLOCK_SIZE) {
            int k_end = min(kk + BLOCK_SIZE, N);
            for (int jj = 0; jj < N; jj += BLOCK_SIZE) {
                int j_end = min(jj + BLOCK_SIZE, N);
                for (int i = ii; i < i_end; ++i) {
                    const size_t i_off = static_cast<size_t>(i) * N;
                    for (int k = kk; k < k_end; ++k) {
                        const size_t k_off = static_cast<size_t>(k) * N;
                        __m256d r = _mm256_set1_pd(A[i_off + k]);
                        int j = jj;
                        for (; j <= j_end - 8; j += 8) {
                            __m256d c0 = _mm256_loadu_pd(&C[i_off + j]);
                            __m256d b0 = _mm256_loadu_pd(&B[k_off + j]);
                            c0 = _mm256_fmadd_pd(r, b0, c0);
                            _mm256_storeu_pd(&C[i_off + j], c0);

                            __m256d c1 = _mm256_loadu_pd(&C[i_off + j + 4]);
                            __m256d b1 = _mm256_loadu_pd(&B[k_off + j + 4]);
                            c1 = _mm256_fmadd_pd(r, b1, c1);
                            _mm256_storeu_pd(&C[i_off + j + 4], c1);
                        }
                        for (; j <= j_end - 4; j += 4) {
                            __m256d c_val = _mm256_loadu_pd(&C[i_off + j]);
                            __m256d b_val = _mm256_loadu_pd(&B[k_off + j]);
                            c_val = _mm256_fmadd_pd(r, b_val, c_val);
                            _mm256_storeu_pd(&C[i_off + j], c_val);
                        }
                        const double r_scalar = A[i_off + k];
                        for (; j < j_end; ++j) {
                            C[i_off + j] += r_scalar * B[k_off + j];
                        }
                    }
                }
            }
        }
    }
#elif defined(EXPLICIT_SIMD) && defined(__ARM_NEON)
    for (int ii = 0; ii < N; ii += BLOCK_SIZE) {
        int i_end = min(ii + BLOCK_SIZE, N);
        for (int kk = 0; kk < N; kk += BLOCK_SIZE) {
            int k_end = min(kk + BLOCK_SIZE, N);
            for (int jj = 0; jj < N; jj += BLOCK_SIZE) {
                int j_end = min(jj + BLOCK_SIZE, N);
                for (int i = ii; i < i_end; ++i) {
                    const size_t i_off = static_cast<size_t>(i) * N;
                    for (int k = kk; k < k_end; ++k) {
                        const size_t k_off = static_cast<size_t>(k) * N;
                        float64x2_t r = vdupq_n_f64(A[i_off + k]);
                        int j = jj;
                        for (; j <= j_end - 4; j += 4) {
                            float64x2_t c0 = vld1q_f64(&C[i_off + j]);
                            float64x2_t b0 = vld1q_f64(&B[k_off + j]);
                            c0 = vfmaq_f64(c0, r, b0);
                            vst1q_f64(&C[i_off + j], c0);

                            float64x2_t c1 = vld1q_f64(&C[i_off + j + 2]);
                            float64x2_t b1 = vld1q_f64(&B[k_off + j + 2]);
                            c1 = vfmaq_f64(c1, r, b1);
                            vst1q_f64(&C[i_off + j + 2], c1);
                        }
                        const double r_scalar = A[i_off + k];
                        for (; j < j_end; ++j) {
                            C[i_off + j] += r_scalar * B[k_off + j];
                        }
                    }
                }
            }
        }
    }
#else
    for (int ii = 0; ii < N; ii += BLOCK_SIZE) {
        int i_end = min(ii + BLOCK_SIZE, N);
        for (int kk = 0; kk < N; kk += BLOCK_SIZE) {
            int k_end = min(kk + BLOCK_SIZE, N);
            for (int jj = 0; jj < N; jj += BLOCK_SIZE) {
                int j_end = min(jj + BLOCK_SIZE, N);
                for (int i = ii; i < i_end; ++i) {
                    const size_t i_off = static_cast<size_t>(i) * N;
                    for (int k = kk; k < k_end; ++k) {
                        const size_t k_off = static_cast<size_t>(k) * N;
                        double r = A[i_off + k];
                        for (int j = jj; j < j_end; ++j) {
                            C[i_off + j] += r * B[k_off + j];
                        }
                    }
                }
            }
        }
    }
#endif
}

int main(int argc, char** argv) {
    const int N = (argc > 1) ? atoi(argv[1]) : 4096;
    const size_t total_elems = static_cast<size_t>(N) * N;
    vector<double> A(total_elems, 1.0), B(total_elems, 2.0), C(total_elems, 0.0);

    auto start = chrono::high_resolution_clock::now();

    matmul_ikj(A.data(), B.data(), C.data(), N);

    auto end = chrono::high_resolution_clock::now();
    chrono::duration<double, std::milli> duration = end - start;

    double checksum = 0.0;
    for (size_t i = 0; i < total_elems; ++i) {
        checksum += C[i];
    }

    cout << "Waktu Matriks (Sekuensial C++): " << duration.count() << " ms\n";
    cout << fixed << setprecision(1);
    cout << "Checksum: " << checksum << "\n";
    cout << "[HASIL] Program: Matriks | Tipe: Sekuensial C++ | N: " << N
         << " | Waktu: " << duration.count() << " ms | Comm: 0.0 ms | Compute: " << duration.count()
         << " ms | Checksum: " << checksum << "\n";

    return 0;
}

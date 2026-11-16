#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

using namespace std;

void matmul_ikj(const double* A, const double* B, double* C, int N) {
#if defined(EXPLICIT_SIMD) && defined(__AVX2__)
    for (int i = 0; i < N; ++i) {
        for (int k = 0; k < N; ++k) {
            __m256d r = _mm256_set1_pd(A[i * N + k]);
            int j = 0;
            for (; j <= N - 4; j += 4) {
                __m256d c_val = _mm256_loadu_pd(&C[i * N + j]);
                __m256d b_val = _mm256_loadu_pd(&B[k * N + j]);
                c_val = _mm256_fmadd_pd(r, b_val, c_val);
                _mm256_storeu_pd(&C[i * N + j], c_val);
            }
            for (; j < N; ++j) {
                C[i * N + j] += A[i * N + k] * B[k * N + j];
            }
        }
    }
#elif defined(EXPLICIT_SIMD) && defined(__ARM_NEON)
    for (int i = 0; i < N; ++i) {
        for (int k = 0; k < N; ++k) {
            float64x2_t r = vdupq_n_f64(A[i * N + k]);
            int j = 0;
            for (; j <= N - 4; j += 4) {
                float64x2_t c0 = vld1q_f64(&C[i * N + j]);
                float64x2_t b0 = vld1q_f64(&B[k * N + j]);
                c0 = vfmaq_f64(c0, r, b0);
                vst1q_f64(&C[i * N + j], c0);

                float64x2_t c1 = vld1q_f64(&C[i * N + j + 2]);
                float64x2_t b1 = vld1q_f64(&B[k * N + j + 2]);
                c1 = vfmaq_f64(c1, r, b1);
                vst1q_f64(&C[i * N + j + 2], c1);
            }
            for (; j < N; ++j) {
                C[i * N + j] += A[i * N + k] * B[k * N + j];
            }
        }
    }
#else
    for (int i = 0; i < N; ++i) {
        for (int k = 0; k < N; ++k) {
            double r = A[i * N + k];
            for (int j = 0; j < N; ++j) {
                C[i * N + j] += r * B[k * N + j];
            }
        }
    }
#endif
}

int main() {
    const int N = 2048;
    vector<double> A(N * N, 1.0), B(N * N, 2.0), C(N * N, 0.0);

    auto start = chrono::high_resolution_clock::now();

    matmul_ikj(A.data(), B.data(), C.data(), N);

    auto end = chrono::high_resolution_clock::now();
    chrono::duration<double, std::milli> duration = end - start;

    double checksum = 0.0;
    for (int i = 0; i < N * N; ++i) {
        checksum += C[i];
    }

    cout << "Waktu Matriks (Sekuensial C++): " << duration.count() << " ms\n";
    cout << fixed << setprecision(1);
    cout << "Checksum: " << checksum << "\n";
    cout << "[HASIL] Program: Matriks | Tipe: Sekuensial C++ | N: " << N
         << " | Waktu: " << duration.count() << " ms | Checksum: " << checksum << "\n";

    return 0;
}

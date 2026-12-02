#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <cstdlib>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

using namespace std;

// Kernel Gaussian / Binomial 5x5 ternormalisasi
const double KERNEL[5][5] = {
    {1.0 / 256.0,  4.0 / 256.0,  6.0 / 256.0,  4.0 / 256.0, 1.0 / 256.0},
    {4.0 / 256.0, 16.0 / 256.0, 24.0 / 256.0, 16.0 / 256.0, 4.0 / 256.0},
    {6.0 / 256.0, 24.0 / 256.0, 36.0 / 256.0, 24.0 / 256.0, 6.0 / 256.0},
    {4.0 / 256.0, 16.0 / 256.0, 24.0 / 256.0, 16.0 / 256.0, 4.0 / 256.0},
    {1.0 / 256.0,  4.0 / 256.0,  6.0 / 256.0,  4.0 / 256.0, 1.0 / 256.0}
};

void conv_2d_compute(const double* __restrict__ input, double* __restrict__ output, int N) {
    const int R = 2;
#if defined(EXPLICIT_SIMD) && defined(__AVX2__)
    for (int i = 0; i < N; ++i) {
        // Boundary left [0, R)
        for (int j = 0; j < R; ++j) {
            double sum = 0.0;
            for (int ki = -R; ki <= R; ++ki) {
                int ni = i + ki;
                if (ni < 0 || ni >= N) continue;
                for (int kj = -R; kj <= R; ++kj) {
                    int nj = j + kj;
                    if (nj >= 0 && nj < N) {
                        sum += input[ni * N + nj] * KERNEL[ki + R][kj + R];
                    }
                }
            }
            output[i * N + j] = sum;
        }

        // Vectorized bulk [R, N - R] (AVX2: 4 doubles)
        int j = R;
        for (; j <= N - R - 4; j += 4) {
            __m256d acc = _mm256_setzero_pd();
            for (int ki = -R; ki <= R; ++ki) {
                int ni = i + ki;
                if (ni < 0 || ni >= N) continue;
                for (int kj = -R; kj <= R; ++kj) {
                    __m256d w = _mm256_set1_pd(KERNEL[ki + R][kj + R]);
                    __m256d val = _mm256_loadu_pd(&input[ni * N + j + kj]);
                    acc = _mm256_fmadd_pd(w, val, acc);
                }
            }
            _mm256_storeu_pd(&output[i * N + j], acc);
        }
        for (; j < N - R; ++j) {
            double sum = 0.0;
            for (int ki = -R; ki <= R; ++ki) {
                int ni = i + ki;
                if (ni < 0 || ni >= N) continue;
                for (int kj = -R; kj <= R; ++kj) {
                    sum += input[ni * N + j + kj] * KERNEL[ki + R][kj + R];
                }
            }
            output[i * N + j] = sum;
        }

        // Boundary right [N - R, N)
        for (j = N - R; j < N; ++j) {
            double sum = 0.0;
            for (int ki = -R; ki <= R; ++ki) {
                int ni = i + ki;
                if (ni < 0 || ni >= N) continue;
                for (int kj = -R; kj <= R; ++kj) {
                    int nj = j + kj;
                    if (nj >= 0 && nj < N) {
                        sum += input[ni * N + nj] * KERNEL[ki + R][kj + R];
                    }
                }
            }
            output[i * N + j] = sum;
        }
    }
#elif defined(EXPLICIT_SIMD) && defined(__ARM_NEON)
    for (int i = 0; i < N; ++i) {
        // Boundary left [0, R)
        for (int j = 0; j < R; ++j) {
            double sum = 0.0;
            for (int ki = -R; ki <= R; ++ki) {
                int ni = i + ki;
                if (ni < 0 || ni >= N) continue;
                for (int kj = -R; kj <= R; ++kj) {
                    int nj = j + kj;
                    if (nj >= 0 && nj < N) {
                        sum += input[ni * N + nj] * KERNEL[ki + R][kj + R];
                    }
                }
            }
            output[i * N + j] = sum;
        }

        // Vectorized bulk [R, N - R] (NEON: 2 doubles)
        int j = R;
        for (; j <= N - R - 2; j += 2) {
            float64x2_t acc = vdupq_n_f64(0.0);
            for (int ki = -R; ki <= R; ++ki) {
                int ni = i + ki;
                if (ni < 0 || ni >= N) continue;
                for (int kj = -R; kj <= R; ++kj) {
                    float64x2_t w = vdupq_n_f64(KERNEL[ki + R][kj + R]);
                    float64x2_t val = vld1q_f64(&input[ni * N + j + kj]);
                    acc = vfmaq_f64(acc, w, val);
                }
            }
            vst1q_f64(&output[i * N + j], acc);
        }
        for (; j < N - R; ++j) {
            double sum = 0.0;
            for (int ki = -R; ki <= R; ++ki) {
                int ni = i + ki;
                if (ni < 0 || ni >= N) continue;
                for (int kj = -R; kj <= R; ++kj) {
                    sum += input[ni * N + j + kj] * KERNEL[ki + R][kj + R];
                }
            }
            output[i * N + j] = sum;
        }

        // Boundary right [N - R, N)
        for (j = N - R; j < N; ++j) {
            double sum = 0.0;
            for (int ki = -R; ki <= R; ++ki) {
                int ni = i + ki;
                if (ni < 0 || ni >= N) continue;
                for (int kj = -R; kj <= R; ++kj) {
                    int nj = j + kj;
                    if (nj >= 0 && nj < N) {
                        sum += input[ni * N + nj] * KERNEL[ki + R][kj + R];
                    }
                }
            }
            output[i * N + j] = sum;
        }
    }
#else
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            double sum = 0.0;
            for (int ki = -2; ki <= 2; ++ki) {
                int ni = i + ki;
                if (ni < 0 || ni >= N) continue;
                for (int kj = -2; kj <= 2; ++kj) {
                    int nj = j + kj;
                    if (nj < 0 || nj >= N) continue;
                    sum += input[ni * N + nj] * KERNEL[ki + 2][kj + 2];
                }
            }
            output[i * N + j] = sum;
        }
    }
#endif
}

int main(int argc, char** argv) {
    const int N = (argc > 1) ? atoi(argv[1]) : 8192;
    const size_t total_elems = static_cast<size_t>(N) * N;
    vector<double> input(total_elems);
    vector<double> output(total_elems, 0.0);

    for (int i = 0; i < N; ++i) {
        const size_t row_off = static_cast<size_t>(i) * N;
        for (int j = 0; j < N; ++j) {
            input[row_off + j] = ((i + j) % 10) * 1.0;
        }
    }

    auto start = chrono::high_resolution_clock::now();

    conv_2d_compute(input.data(), output.data(), N);

    auto end = chrono::high_resolution_clock::now();
    chrono::duration<double, std::milli> duration = end - start;

    double checksum = 0.0;
    for (size_t i = 0; i < total_elems; ++i) {
        checksum += output[i];
    }

    cout << "Waktu Konvolusi (Sekuensial C++): " << duration.count() << " ms\n";
    cout << fixed << setprecision(6);
    cout << "Checksum: " << checksum << "\n";
    cout << "[HASIL] Program: Konvolusi | Tipe: Sekuensial C++ | N: " << N
         << " | Waktu: " << duration.count() << " ms | Comm: 0.0 ms | Compute: " << duration.count()
         << " ms | Checksum: " << checksum << "\n";

    return 0;
}

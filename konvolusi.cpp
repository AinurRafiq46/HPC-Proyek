#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <algorithm>
#include <cstdlib>
#include <cstddef>
#include <utility>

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

inline void pretouch_memory(double* ptr, size_t len) {
    volatile double* vptr = ptr;
    for (size_t i = 0; i < len; i += 512) {
        vptr[i] = vptr[i];
    }
    if (len > 0) {
        vptr[len - 1] = vptr[len - 1];
    }
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void conv_2d_compute(const double* __restrict__ in_with_halo, double* __restrict__ out_inner,
                     size_t local_rows, size_t N) {
    const ptrdiff_t n_s = static_cast<ptrdiff_t>(N);
    const ptrdiff_t rows_s = static_cast<ptrdiff_t>(local_rows);
    const ptrdiff_t R = 2;
#if defined(EXPLICIT_SIMD) && defined(__AVX2__)
    for (ptrdiff_t r = 0; r < rows_s; ++r) {
        const ptrdiff_t i_halo = r + R;
        const size_t out_row_off = static_cast<size_t>(r) * N;
        const ptrdiff_t left_end = min(R, n_s);

        for (ptrdiff_t j = 0; j < left_end; ++j) {
            double sum = 0.0;
            for (ptrdiff_t ki = -R; ki <= R; ++ki) {
                const size_t in_row_off = static_cast<size_t>(i_halo + ki) * N;
                for (ptrdiff_t kj = -R; kj <= R; ++kj) {
                    ptrdiff_t nj = j + kj;
                    if (nj >= 0 && nj < n_s) {
                        sum += in_with_halo[in_row_off + static_cast<size_t>(nj)] * KERNEL[ki + R][kj + R];
                    }
                }
            }
            out_inner[out_row_off + static_cast<size_t>(j)] = sum;
        }

        ptrdiff_t j = R;
        for (; j <= n_s - R - 8; j += 8) {
            __m256d acc0 = _mm256_setzero_pd();
            __m256d acc1 = _mm256_setzero_pd();
            for (ptrdiff_t ki = -R; ki <= R; ++ki) {
                const size_t in_row_off = static_cast<size_t>(i_halo + ki) * N;
                for (ptrdiff_t kj = -R; kj <= R; ++kj) {
                    __m256d w = _mm256_set1_pd(KERNEL[ki + R][kj + R]);
                    const size_t idx = in_row_off + static_cast<size_t>(j + kj);
                    __m256d val0 = _mm256_loadu_pd(&in_with_halo[idx]);
                    __m256d val1 = _mm256_loadu_pd(&in_with_halo[idx + 4]);
                    acc0 = _mm256_fmadd_pd(w, val0, acc0);
                    acc1 = _mm256_fmadd_pd(w, val1, acc1);
                }
            }
            _mm256_storeu_pd(&out_inner[out_row_off + static_cast<size_t>(j)], acc0);
            _mm256_storeu_pd(&out_inner[out_row_off + static_cast<size_t>(j + 4)], acc1);
        }
        for (; j <= n_s - R - 4; j += 4) {
            __m256d acc = _mm256_setzero_pd();
            for (ptrdiff_t ki = -R; ki <= R; ++ki) {
                const size_t in_row_off = static_cast<size_t>(i_halo + ki) * N;
                for (ptrdiff_t kj = -R; kj <= R; ++kj) {
                    __m256d w = _mm256_set1_pd(KERNEL[ki + R][kj + R]);
                    __m256d val = _mm256_loadu_pd(&in_with_halo[in_row_off + static_cast<size_t>(j + kj)]);
                    acc = _mm256_fmadd_pd(w, val, acc);
                }
            }
            _mm256_storeu_pd(&out_inner[out_row_off + static_cast<size_t>(j)], acc);
        }
        for (; j < n_s - R; ++j) {
            double sum = 0.0;
            for (ptrdiff_t ki = -R; ki <= R; ++ki) {
                const size_t in_row_off = static_cast<size_t>(i_halo + ki) * N;
                for (ptrdiff_t kj = -R; kj <= R; ++kj) {
                    sum += in_with_halo[in_row_off + static_cast<size_t>(j + kj)] * KERNEL[ki + R][kj + R];
                }
            }
            out_inner[out_row_off + static_cast<size_t>(j)] = sum;
        }

        for (j = max(R, n_s - R); j < n_s; ++j) {
            double sum = 0.0;
            for (ptrdiff_t ki = -R; ki <= R; ++ki) {
                const size_t in_row_off = static_cast<size_t>(i_halo + ki) * N;
                for (ptrdiff_t kj = -R; kj <= R; ++kj) {
                    ptrdiff_t nj = j + kj;
                    if (nj >= 0 && nj < n_s) {
                        sum += in_with_halo[in_row_off + static_cast<size_t>(nj)] * KERNEL[ki + R][kj + R];
                    }
                }
            }
            out_inner[out_row_off + static_cast<size_t>(j)] = sum;
        }
    }
#elif defined(EXPLICIT_SIMD) && defined(__ARM_NEON)
    for (ptrdiff_t r = 0; r < rows_s; ++r) {
        const ptrdiff_t i_halo = r + R;
        const size_t out_row_off = static_cast<size_t>(r) * N;
        const ptrdiff_t left_end = min(R, n_s);

        for (ptrdiff_t j = 0; j < left_end; ++j) {
            double sum = 0.0;
            for (ptrdiff_t ki = -R; ki <= R; ++ki) {
                const size_t in_row_off = static_cast<size_t>(i_halo + ki) * N;
                for (ptrdiff_t kj = -R; kj <= R; ++kj) {
                    ptrdiff_t nj = j + kj;
                    if (nj >= 0 && nj < n_s) {
                        sum += in_with_halo[in_row_off + static_cast<size_t>(nj)] * KERNEL[ki + R][kj + R];
                    }
                }
            }
            out_inner[out_row_off + static_cast<size_t>(j)] = sum;
        }

        ptrdiff_t j = R;
        for (; j <= n_s - R - 4; j += 4) {
            float64x2_t acc0 = vdupq_n_f64(0.0);
            float64x2_t acc1 = vdupq_n_f64(0.0);
            for (ptrdiff_t ki = -R; ki <= R; ++ki) {
                const size_t in_row_off = static_cast<size_t>(i_halo + ki) * N;
                for (ptrdiff_t kj = -R; kj <= R; ++kj) {
                    float64x2_t w = vdupq_n_f64(KERNEL[ki + R][kj + R]);
                    const size_t idx = in_row_off + static_cast<size_t>(j + kj);
                    float64x2_t val0 = vld1q_f64(&in_with_halo[idx]);
                    float64x2_t val1 = vld1q_f64(&in_with_halo[idx + 2]);
                    acc0 = vfmaq_f64(acc0, w, val0);
                    acc1 = vfmaq_f64(acc1, w, val1);
                }
            }
            vst1q_f64(&out_inner[out_row_off + static_cast<size_t>(j)], acc0);
            vst1q_f64(&out_inner[out_row_off + static_cast<size_t>(j + 2)], acc1);
        }
        for (; j <= n_s - R - 2; j += 2) {
            float64x2_t acc = vdupq_n_f64(0.0);
            for (ptrdiff_t ki = -R; ki <= R; ++ki) {
                const size_t in_row_off = static_cast<size_t>(i_halo + ki) * N;
                for (ptrdiff_t kj = -R; kj <= R; ++kj) {
                    float64x2_t w = vdupq_n_f64(KERNEL[ki + R][kj + R]);
                    float64x2_t val = vld1q_f64(&in_with_halo[in_row_off + static_cast<size_t>(j + kj)]);
                    acc = vfmaq_f64(acc, w, val);
                }
            }
            vst1q_f64(&out_inner[out_row_off + static_cast<size_t>(j)], acc);
        }
        for (; j < n_s - R; ++j) {
            double sum = 0.0;
            for (ptrdiff_t ki = -R; ki <= R; ++ki) {
                const size_t in_row_off = static_cast<size_t>(i_halo + ki) * N;
                for (ptrdiff_t kj = -R; kj <= R; ++kj) {
                    sum += in_with_halo[in_row_off + static_cast<size_t>(j + kj)] * KERNEL[ki + R][kj + R];
                }
            }
            out_inner[out_row_off + static_cast<size_t>(j)] = sum;
        }

        for (j = max(R, n_s - R); j < n_s; ++j) {
            double sum = 0.0;
            for (ptrdiff_t ki = -R; ki <= R; ++ki) {
                const size_t in_row_off = static_cast<size_t>(i_halo + ki) * N;
                for (ptrdiff_t kj = -R; kj <= R; ++kj) {
                    ptrdiff_t nj = j + kj;
                    if (nj >= 0 && nj < n_s) {
                        sum += in_with_halo[in_row_off + static_cast<size_t>(nj)] * KERNEL[ki + R][kj + R];
                    }
                }
            }
            out_inner[out_row_off + static_cast<size_t>(j)] = sum;
        }
    }
#else
    for (ptrdiff_t r = 0; r < rows_s; ++r) {
        const ptrdiff_t i_halo = r + R;
        const size_t out_row_off = static_cast<size_t>(r) * N;
        for (ptrdiff_t j = 0; j < n_s; ++j) {
            double sum = 0.0;
            for (ptrdiff_t ki = -R; ki <= R; ++ki) {
                const size_t in_row_off = static_cast<size_t>(i_halo + ki) * N;
                for (ptrdiff_t kj = -R; kj <= R; ++kj) {
                    ptrdiff_t nj = j + kj;
                    if (nj >= 0 && nj < n_s) {
                        sum += in_with_halo[in_row_off + static_cast<size_t>(nj)] * KERNEL[ki + R][kj + R];
                    }
                }
            }
            out_inner[out_row_off + static_cast<size_t>(j)] = sum;
        }
    }
#endif
}

int main(int argc, char** argv) {
    const size_t N = (argc > 1) ? static_cast<size_t>(atoll(argv[1])) : 4096;
    const int ITERS = (argc > 2) ? atoi(argv[2]) : 30;
    const size_t R = 2;
    const size_t padded_elems = (N + 2 * R) * N;
    const size_t total_elems = N * N;

    // Gunakan zero-padded baris atas & bawah identik dengan struktur buffer MPI
    vector<double> input(padded_elems, 0.0);
    vector<double> output(padded_elems, 0.0);

    for (size_t i = 0; i < N; ++i) {
        const size_t row_off = (i + R) * N;
        for (size_t j = 0; j < N; ++j) {
            input[row_off + j] = static_cast<double>((i + j) % 10);
        }
    }

    // Pre-touch halaman memori sebelum timer dimulai
    pretouch_memory(input.data(), padded_elems);
    pretouch_memory(output.data(), padded_elems);

    auto start = chrono::high_resolution_clock::now();

    for (int iter = 0; iter < ITERS; ++iter) {
        conv_2d_compute(input.data(), &output[R * N], N, N);
        swap(input, output);
    }

    auto end = chrono::high_resolution_clock::now();
    double total_ms = chrono::duration<double, std::milli>(end - start).count();

    // Setelah ITERS kali swap, hasil akhir berada di &input[R * N]
    double checksum = 0.0;
    const double* final_ptr = &input[R * N];
    for (size_t i = 0; i < total_elems; ++i) {
        checksum += final_ptr[i];
    }

    cout << fixed << setprecision(3);
    cout << "Waktu Konvolusi (Sekuensial C++, " << ITERS << " Iterasi): " << total_ms << " ms\n";
    cout << fixed << setprecision(6);
    cout << "Checksum: " << checksum << "\n";
    cout << "[HASIL] Program: Konvolusi | Tipe: Sekuensial C++ | N: " << N
         << " | Iters: " << ITERS
         << " | Waktu: " << setprecision(3) << total_ms
         << " ms | Comm: 0.000 ms | Compute: " << total_ms
         << " ms | Checksum: " << setprecision(6) << checksum << "\n";

    return 0;
}

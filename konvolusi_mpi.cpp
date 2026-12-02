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

void conv_2d_local_compute(const double* __restrict__ local_with_halo, double* __restrict__ local_out,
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
                        sum += local_with_halo[in_row_off + static_cast<size_t>(nj)] * KERNEL[ki + R][kj + R];
                    }
                }
            }
            local_out[out_row_off + static_cast<size_t>(j)] = sum;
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
                    __m256d val0 = _mm256_loadu_pd(&local_with_halo[idx]);
                    __m256d val1 = _mm256_loadu_pd(&local_with_halo[idx + 4]);
                    acc0 = _mm256_fmadd_pd(w, val0, acc0);
                    acc1 = _mm256_fmadd_pd(w, val1, acc1);
                }
            }
            _mm256_storeu_pd(&local_out[out_row_off + static_cast<size_t>(j)], acc0);
            _mm256_storeu_pd(&local_out[out_row_off + static_cast<size_t>(j + 4)], acc1);
        }
        for (; j <= n_s - R - 4; j += 4) {
            __m256d acc = _mm256_setzero_pd();
            for (ptrdiff_t ki = -R; ki <= R; ++ki) {
                const size_t in_row_off = static_cast<size_t>(i_halo + ki) * N;
                for (ptrdiff_t kj = -R; kj <= R; ++kj) {
                    __m256d w = _mm256_set1_pd(KERNEL[ki + R][kj + R]);
                    __m256d val = _mm256_loadu_pd(&local_with_halo[in_row_off + static_cast<size_t>(j + kj)]);
                    acc = _mm256_fmadd_pd(w, val, acc);
                }
            }
            _mm256_storeu_pd(&local_out[out_row_off + static_cast<size_t>(j)], acc);
        }
        for (; j < n_s - R; ++j) {
            double sum = 0.0;
            for (ptrdiff_t ki = -R; ki <= R; ++ki) {
                const size_t in_row_off = static_cast<size_t>(i_halo + ki) * N;
                for (ptrdiff_t kj = -R; kj <= R; ++kj) {
                    sum += local_with_halo[in_row_off + static_cast<size_t>(j + kj)] * KERNEL[ki + R][kj + R];
                }
            }
            local_out[out_row_off + static_cast<size_t>(j)] = sum;
        }

        for (j = max(R, n_s - R); j < n_s; ++j) {
            double sum = 0.0;
            for (ptrdiff_t ki = -R; ki <= R; ++ki) {
                const size_t in_row_off = static_cast<size_t>(i_halo + ki) * N;
                for (ptrdiff_t kj = -R; kj <= R; ++kj) {
                    ptrdiff_t nj = j + kj;
                    if (nj >= 0 && nj < n_s) {
                        sum += local_with_halo[in_row_off + static_cast<size_t>(nj)] * KERNEL[ki + R][kj + R];
                    }
                }
            }
            local_out[out_row_off + static_cast<size_t>(j)] = sum;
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
                        sum += local_with_halo[in_row_off + static_cast<size_t>(nj)] * KERNEL[ki + R][kj + R];
                    }
                }
            }
            local_out[out_row_off + static_cast<size_t>(j)] = sum;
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
                    float64x2_t val0 = vld1q_f64(&local_with_halo[idx]);
                    float64x2_t val1 = vld1q_f64(&local_with_halo[idx + 2]);
                    acc0 = vfmaq_f64(acc0, w, val0);
                    acc1 = vfmaq_f64(acc1, w, val1);
                }
            }
            vst1q_f64(&local_out[out_row_off + static_cast<size_t>(j)], acc0);
            vst1q_f64(&local_out[out_row_off + static_cast<size_t>(j + 2)], acc1);
        }
        for (; j <= n_s - R - 2; j += 2) {
            float64x2_t acc = vdupq_n_f64(0.0);
            for (ptrdiff_t ki = -R; ki <= R; ++ki) {
                const size_t in_row_off = static_cast<size_t>(i_halo + ki) * N;
                for (ptrdiff_t kj = -R; kj <= R; ++kj) {
                    float64x2_t w = vdupq_n_f64(KERNEL[ki + R][kj + R]);
                    float64x2_t val = vld1q_f64(&local_with_halo[in_row_off + static_cast<size_t>(j + kj)]);
                    acc = vfmaq_f64(acc, w, val);
                }
            }
            vst1q_f64(&local_out[out_row_off + static_cast<size_t>(j)], acc);
        }
        for (; j < n_s - R; ++j) {
            double sum = 0.0;
            for (ptrdiff_t ki = -R; ki <= R; ++ki) {
                const size_t in_row_off = static_cast<size_t>(i_halo + ki) * N;
                for (ptrdiff_t kj = -R; kj <= R; ++kj) {
                    sum += local_with_halo[in_row_off + static_cast<size_t>(j + kj)] * KERNEL[ki + R][kj + R];
                }
            }
            local_out[out_row_off + static_cast<size_t>(j)] = sum;
        }

        for (j = max(R, n_s - R); j < n_s; ++j) {
            double sum = 0.0;
            for (ptrdiff_t ki = -R; ki <= R; ++ki) {
                const size_t in_row_off = static_cast<size_t>(i_halo + ki) * N;
                for (ptrdiff_t kj = -R; kj <= R; ++kj) {
                    ptrdiff_t nj = j + kj;
                    if (nj >= 0 && nj < n_s) {
                        sum += local_with_halo[in_row_off + static_cast<size_t>(nj)] * KERNEL[ki + R][kj + R];
                    }
                }
            }
            local_out[out_row_off + static_cast<size_t>(j)] = sum;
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
                        sum += local_with_halo[in_row_off + static_cast<size_t>(nj)] * KERNEL[ki + R][kj + R];
                    }
                }
            }
            local_out[out_row_off + static_cast<size_t>(j)] = sum;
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
    const int ITERS = (argc > 2) ? atoi(argv[2]) : 30;
    const size_t total_elems = N * N;
    const size_t R = 2;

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
    const size_t halo_elems = (local_rows + 2 * R) * N;
    const size_t local_elems = local_rows * N;

    vector<double> input, output;
    if (rank == 0) {
        input.resize(total_elems, 0.0);
        output.resize(total_elems, 0.0);
        for (size_t i = 0; i < N; ++i) {
            const size_t row_off = i * N;
            for (size_t j = 0; j < N; ++j) {
                input[row_off + j] = static_cast<double>((i + j) % 10);
            }
        }
        pretouch_memory(input.data(), total_elems);
        pretouch_memory(output.data(), total_elems);
    }

    vector<double> local_with_halo(halo_elems, 0.0);
    vector<double> local_out(local_elems, 0.0);
    pretouch_memory(local_with_halo.data(), halo_elems);
    pretouch_memory(local_out.data(), local_elems);

    const int top_rank = (rank > 0) ? rank - 1 : MPI_PROC_NULL;
    const int bottom_rank = (rank < size - 1) ? rank + 1 : MPI_PROC_NULL;
    const int TAG_UP = 101;
    const int TAG_DOWN = 102;
    const int halo_msg_count = static_cast<int>(R * N);

    MPI_Barrier(MPI_COMM_WORLD);
    auto t_start = chrono::high_resolution_clock::now();

    // 1. Scatterv sekali di awal
    MPI_Scatterv(rank == 0 ? input.data() : nullptr, sendcounts.data(), displs.data(), MPI_DOUBLE,
                 &local_with_halo[R * N], static_cast<int>(local_elems), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    double compute_ms = 0.0;

    // 2. Loop iteratif ITERS kali: Halo Exchange + Komputasi Lokal
    for (int iter = 0; iter < ITERS; ++iter) {
        MPI_Request reqs[4];
        MPI_Isend(&local_with_halo[R * N], halo_msg_count, MPI_DOUBLE, top_rank, TAG_UP, MPI_COMM_WORLD, &reqs[0]);
        MPI_Irecv(&local_with_halo[0], halo_msg_count, MPI_DOUBLE, top_rank, TAG_DOWN, MPI_COMM_WORLD, &reqs[1]);

        MPI_Isend(&local_with_halo[local_rows * N], halo_msg_count, MPI_DOUBLE, bottom_rank, TAG_DOWN, MPI_COMM_WORLD, &reqs[2]);
        MPI_Irecv(&local_with_halo[(local_rows + R) * N], halo_msg_count, MPI_DOUBLE, bottom_rank, TAG_UP, MPI_COMM_WORLD, &reqs[3]);

        MPI_Waitall(4, reqs, MPI_STATUSES_IGNORE);

        auto t_comp_start = chrono::high_resolution_clock::now();

        conv_2d_local_compute(local_with_halo.data(), local_out.data(), local_rows, N);

        if (iter < ITERS - 1) {
            copy(local_out.begin(), local_out.end(), local_with_halo.begin() + static_cast<ptrdiff_t>(R * N));
        }

        auto t_comp_end = chrono::high_resolution_clock::now();
        compute_ms += chrono::duration<double, std::milli>(t_comp_end - t_comp_start).count();
    }

    // 3. Gatherv sekali di akhir
    MPI_Gatherv(local_out.data(), static_cast<int>(local_elems), MPI_DOUBLE,
                rank == 0 ? output.data() : nullptr, sendcounts.data(), displs.data(), MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    auto t_end = chrono::high_resolution_clock::now();

    if (rank == 0) {
        double total_ms = chrono::duration<double, std::milli>(t_end - t_start).count();
        double comm_ms = max(0.0, total_ms - compute_ms);

        double checksum = 0.0;
        for (size_t i = 0; i < total_elems; ++i) {
            checksum += output[i];
        }

        cout << fixed << setprecision(3);
        cout << "Waktu Konvolusi (MPI C++ " << size << " Proses, " << ITERS << " Iterasi): " << total_ms
             << " ms (Comm: " << comm_ms << " ms, Compute: " << compute_ms << " ms)\n";
        cout << fixed << setprecision(6);
        cout << "Checksum: " << checksum << "\n";
        cout << "[HASIL] Program: Konvolusi | Tipe: MPI C++ | P: " << size
             << " | N: " << N << " | Iters: " << ITERS
             << " | Waktu: " << setprecision(3) << total_ms
             << " ms | Comm: " << comm_ms << " ms | Compute: " << compute_ms
             << " ms | Checksum: " << setprecision(6) << checksum << "\n";
    }

    MPI_Finalize();
    return 0;
}

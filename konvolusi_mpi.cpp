#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <cstdlib>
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

void conv_2d_local_compute(const double* __restrict__ local_with_halo, double* __restrict__ local_out, int local_rows, int N) {
    const int R = 2;
#if defined(EXPLICIT_SIMD) && defined(__AVX2__)
    for (int r = 0; r < local_rows; ++r) {
        int i_halo = r + R;
        for (int j = 0; j < R; ++j) {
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

        int j = R;
        for (; j <= N - R - 4; j += 4) {
            __m256d acc = _mm256_setzero_pd();
            for (int ki = -R; ki <= R; ++ki) {
                int ni_halo = i_halo + ki;
                for (int kj = -R; kj <= R; ++kj) {
                    __m256d w = _mm256_set1_pd(KERNEL[ki + R][kj + R]);
                    __m256d val = _mm256_loadu_pd(&local_with_halo[ni_halo * N + j + kj]);
                    acc = _mm256_fmadd_pd(w, val, acc);
                }
            }
            _mm256_storeu_pd(&local_out[r * N + j], acc);
        }
        for (; j < N - R; ++j) {
            double sum = 0.0;
            for (int ki = -R; ki <= R; ++ki) {
                for (int kj = -R; kj <= R; ++kj) {
                    sum += local_with_halo[(i_halo + ki) * N + j + kj] * KERNEL[ki + R][kj + R];
                }
            }
            local_out[r * N + j] = sum;
        }

        for (j = N - R; j < N; ++j) {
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
#elif defined(EXPLICIT_SIMD) && defined(__ARM_NEON)
    for (int r = 0; r < local_rows; ++r) {
        int i_halo = r + R;
        for (int j = 0; j < R; ++j) {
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

        int j = R;
        for (; j <= N - R - 2; j += 2) {
            float64x2_t acc = vdupq_n_f64(0.0);
            for (int ki = -R; ki <= R; ++ki) {
                int ni_halo = i_halo + ki;
                for (int kj = -R; kj <= R; ++kj) {
                    float64x2_t w = vdupq_n_f64(KERNEL[ki + R][kj + R]);
                    float64x2_t val = vld1q_f64(&local_with_halo[ni_halo * N + j + kj]);
                    acc = vfmaq_f64(acc, w, val);
                }
            }
            vst1q_f64(&local_out[r * N + j], acc);
        }
        for (; j < N - R; ++j) {
            double sum = 0.0;
            for (int ki = -R; ki <= R; ++ki) {
                for (int kj = -R; kj <= R; ++kj) {
                    sum += local_with_halo[(i_halo + ki) * N + j + kj] * KERNEL[ki + R][kj + R];
                }
            }
            local_out[r * N + j] = sum;
        }

        for (j = N - R; j < N; ++j) {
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
#else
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
#endif
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int N = (argc > 1) ? atoi(argv[1]) : 8192;
    const size_t total_elems = static_cast<size_t>(N) * N;
    const int R = 2;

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
        input.resize(total_elems);
        output.resize(total_elems, 0.0);
        for (int i = 0; i < N; ++i) {
            const size_t row_off = static_cast<size_t>(i) * N;
            for (int j = 0; j < N; ++j) {
                input[row_off + j] = ((i + j) % 10) * 1.0;
            }
        }
    }

    vector<double> local_with_halo(static_cast<size_t>(local_rows + 2 * R) * N, 0.0);
    vector<double> local_out(static_cast<size_t>(local_rows) * N, 0.0);

    MPI_Barrier(MPI_COMM_WORLD);
    auto t_start = chrono::high_resolution_clock::now();

    MPI_Scatterv(rank == 0 ? input.data() : nullptr, sendcounts.data(), displs.data(), MPI_DOUBLE,
                 &local_with_halo[static_cast<size_t>(R) * N], local_rows * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    int top_rank = (rank > 0) ? rank - 1 : MPI_PROC_NULL;
    int bottom_rank = (rank < size - 1) ? rank + 1 : MPI_PROC_NULL;

    const int TAG_UP = 101;
    const int TAG_DOWN = 102;
    MPI_Request reqs[4];

    MPI_Isend(&local_with_halo[static_cast<size_t>(R) * N], R * N, MPI_DOUBLE, top_rank, TAG_UP, MPI_COMM_WORLD, &reqs[0]);
    MPI_Irecv(&local_with_halo[0],     R * N, MPI_DOUBLE, top_rank, TAG_DOWN, MPI_COMM_WORLD, &reqs[1]);

    MPI_Isend(&local_with_halo[static_cast<size_t>(local_rows) * N], R * N, MPI_DOUBLE, bottom_rank, TAG_DOWN, MPI_COMM_WORLD, &reqs[2]);
    MPI_Irecv(&local_with_halo[static_cast<size_t>(local_rows + R) * N], R * N, MPI_DOUBLE, bottom_rank, TAG_UP, MPI_COMM_WORLD, &reqs[3]);

    MPI_Waitall(4, reqs, MPI_STATUSES_IGNORE);

    auto t_comp_start = chrono::high_resolution_clock::now();

    conv_2d_local_compute(local_with_halo.data(), local_out.data(), local_rows, N);

    auto t_comp_end = chrono::high_resolution_clock::now();

    MPI_Gatherv(local_out.data(), local_rows * N, MPI_DOUBLE,
                rank == 0 ? output.data() : nullptr, sendcounts.data(), displs.data(), MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    auto t_end = chrono::high_resolution_clock::now();

    if (rank == 0) {
        double total_ms = chrono::duration<double, std::milli>(t_end - t_start).count();
        double compute_ms = chrono::duration<double, std::milli>(t_comp_end - t_comp_start).count();
        double comm_ms = total_ms - compute_ms;

        double checksum = 0.0;
        for (size_t i = 0; i < total_elems; ++i) {
            checksum += output[i];
        }

        cout << "Waktu Konvolusi (MPI C++ " << size << " Proses): " << total_ms
             << " ms (Comm: " << comm_ms << " ms, Compute: " << compute_ms << " ms)\n";
        cout << fixed << setprecision(6);
        cout << "Checksum: " << checksum << "\n";
        cout << "[HASIL] Program: Konvolusi | Tipe: MPI C++ | P: " << size
             << " | N: " << N << " | Waktu: " << total_ms
             << " ms | Comm: " << comm_ms << " ms | Compute: " << compute_ms
             << " ms | Checksum: " << checksum << "\n";
    }

    MPI_Finalize();
    return 0;
}

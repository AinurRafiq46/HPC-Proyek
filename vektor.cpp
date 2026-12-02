#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <cstdlib>
#include <cstddef>

using namespace std;

inline void pretouch_memory(double* ptr, size_t len) {
    volatile double* vptr = ptr;
    for (size_t i = 0; i < len; i += 512) {
        vptr[i] = vptr[i];
    }
    if (len > 0) {
        vptr[len - 1] = vptr[len - 1];
    }
}

void vec_add_inplace(double* __restrict__ A, const double* __restrict__ B, size_t N) {
    for (size_t i = 0; i < N; ++i) {
        A[i] += B[i];
    }
}

int main(int argc, char** argv) {
    const size_t N = (argc > 1) ? static_cast<size_t>(atoll(argv[1])) : 200000000ULL;

    // Alokasi memori (reuse buffer A sebagai penyimpan hasil untuk efisiensi RAM & kesetaraan dengan MPI)
    vector<double> A(N, 1.0), B(N, 2.0);
    pretouch_memory(A.data(), N);
    pretouch_memory(B.data(), N);

    auto start = chrono::high_resolution_clock::now();

    vec_add_inplace(A.data(), B.data(), N);

    auto end = chrono::high_resolution_clock::now();
    double total_ms = chrono::duration<double, std::milli>(end - start).count();

    // Hitung checksum untuk mencegah Dead Code Elimination (DCE)
    double checksum = 0.0;
    for (size_t i = 0; i < N; ++i) {
        checksum += A[i];
    }

    cout << fixed << setprecision(3);
    cout << "Waktu Vektor (Sekuensial C++): " << total_ms << " ms\n";
    cout << fixed << setprecision(1);
    cout << "Checksum: " << checksum << "\n";
    cout << "[HASIL] Program: Vektor | Tipe: Sekuensial C++ | N: " << N
         << " | Waktu: " << setprecision(3) << total_ms
         << " ms | Comm: 0.000 ms | Compute: " << total_ms
         << " ms | Checksum: " << setprecision(1) << checksum << "\n";
    return 0;
}

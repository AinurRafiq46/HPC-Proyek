#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <cstdlib>

using namespace std;

int main(int argc, char** argv) {
    const int N = (argc > 1) ? atoi(argv[1]) : 200000000; // 200 Juta data (f64 / double)
    
    // Alokasi memori
    vector<double> A(N, 1.0), B(N, 2.0), C(N, 0.0);

    auto start = chrono::high_resolution_clock::now();

    for (int i = 0; i < N; ++i) {
        C[i] = A[i] + B[i];
    }

    auto end = chrono::high_resolution_clock::now();
    chrono::duration<double, std::milli> duration = end - start;

    // Hitung checksum untuk mencegah compiler mengabaikan komputasi
    double checksum = 0.0;
    for (int i = 0; i < N; ++i) {
        checksum += C[i];
    }

    cout << "Waktu Vektor (Sekuensial C++): " << duration.count() << " ms\n";
    cout << fixed << setprecision(1);
    cout << "Checksum: " << checksum << "\n";
    cout << "[HASIL] Program: Vektor | Tipe: Sekuensial C++ | N: " << N 
         << " | Waktu: " << duration.count() << " ms | Comm: 0.0 ms | Compute: " << duration.count()
         << " ms | Checksum: " << checksum << "\n";
    return 0;
}

#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>

using namespace std;

// Kernel Gaussian / Binomial 5x5 ternormalisasi
const double KERNEL[5][5] = {
    {1.0 / 256.0,  4.0 / 256.0,  6.0 / 256.0,  4.0 / 256.0, 1.0 / 256.0},
    {4.0 / 256.0, 16.0 / 256.0, 24.0 / 256.0, 16.0 / 256.0, 4.0 / 256.0},
    {6.0 / 256.0, 24.0 / 256.0, 36.0 / 256.0, 24.0 / 256.0, 6.0 / 256.0},
    {4.0 / 256.0, 16.0 / 256.0, 24.0 / 256.0, 16.0 / 256.0, 4.0 / 256.0},
    {1.0 / 256.0,  4.0 / 256.0,  6.0 / 256.0,  4.0 / 256.0, 1.0 / 256.0}
};

int main() {
    const int N = 4096;
    vector<double> input(N * N);
    vector<double> output(N * N, 0.0);

    // Inisialisasi data input secara deterministik
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            input[i * N + j] = ((i + j) % 10) * 1.0;
        }
    }

    auto start = chrono::high_resolution_clock::now();

    // Komputasi Konvolusi 2D dengan Zero-Padding (Radius R = 2)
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

    auto end = chrono::high_resolution_clock::now();
    chrono::duration<double, std::milli> duration = end - start;

    // Hitung Checksum deterministik
    double checksum = 0.0;
    for (int i = 0; i < N * N; ++i) {
        checksum += output[i];
    }

    cout << "Waktu Konvolusi (Sekuensial C++): " << duration.count() << " ms\n";
    cout << fixed << setprecision(6);
    cout << "Checksum: " << checksum << "\n";
    cout << "[HASIL] Program: Konvolusi | Tipe: Sekuensial C++ | N: " << N
         << " | Waktu: " << duration.count() << " ms | Checksum: " << checksum << "\n";

    return 0;
}

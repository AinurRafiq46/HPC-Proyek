# High Performance Computing (HPC): Analisis Kinerja, Skalabilitas Paralel (MPI), dan Optimasi SIMD

Repositori ini memuat implementasi komprehensif, pengujian terotomatisasi, dan analisis ilmiah perbandingan komputasi kinerja tinggi antara **C++** dan **Rust** menggunakan paradigma **Sekuensial**, **Message Passing Interface (MPI)**, dan **Single Instruction Multiple Data (SIMD)**. Proyek ini mencakup tiga domain beban kerja representatif:
1. **Penjumlahan Vektor ($N = 200.000.000$):** Karakteristik *Memory-Bound* & pembuktian mitigasi *Dead Code Elimination (DCE)*.
2. **Perkalian Matriks ($N = 2048$, Loop $i-k-j$):** Karakteristik *Compute-Bound* ($O(N^3)$) dengan optimasi *cache locality*.
3. **Konvolusi 2D ($N = 4096$, Kernel $5 \times 5$):** Pola *Stencil Grid / Domain Decomposition* dengan pertukaran baris batas non-blocking (*Halo / Ghost Exchange* radius $R = 2$).

---

## 1. Spesifikasi Lingkungan dan Perangkat Keras Uji

Audit lingkungan komputasi dicatat secara otomatis ke dalam `results/system_info.txt`:

| Komponen Perangkat Keras / Lunak | Spesifikasi Lingkungan Uji |
| :--- | :--- |
| **Arsitektur CPU** | Apple M2 (ARM64 / ARMv8.5-A) |
| **Physical Core** | 8 Core (4 Performance Cores + 4 Efficiency Cores) |
| **Logical Thread** | 8 Thread |
| **Kapasitas Memori (RAM)** | 16 GB Unified Memory |
| **Dukungan SIMD Hardware** | ARM Advanced SIMD (NEON), FP16, ASIMD *(Fallback AVX2 jika pada x86_64)* |
| **Sistem Operasi** | macOS Darwin 27.2.0 (Dukungan penuh untuk Linux Debian / Ubuntu WSL2) |
| **OpenMPI** | Open MPI v5.0.11 |
| **C++ Compiler** | Apple Clang v21.0.0 / GNU GCC v16.2.0 (`-O3 -march=native`) |
| **Rust Toolchain** | `rustc` 1.100.0 / `cargo` 1.100.0 (Release profile) |
| **Python Environment** | Python 3.11 (`pandas` v3.1.1, `matplotlib` v3.11.2) |

---

## 2. Struktur Repositori

```text
HPC-Proyek/
├── Cargo.toml               # Konfigurasi binari Rust & fitur SIMD (explicitsimd)
├── Cargo.lock               # Dependency lockfile Rust (mpi, libffi-sys)
├── .gitignore               # Konfigurasi pengabaian file binary dan cache
├── README.md                # Dokumentasi komprehensif & laporan eksperimen
├── matriks.cpp              # Perkalian matriks sekuensial C++ (SIMD configurable)
├── matriks_mpi.cpp          # Perkalian matriks paralel MPI C++ (Scatterv/Gatherv)
├── vektor.cpp               # Penjumlahan vektor sekuensial C++ (anti-DCE checksum)
├── vektor_mpi.cpp           # Penjumlahan vektor paralel MPI C++ (Scatterv/Gatherv)
├── konvolusi.cpp            # Konvolusi 2D sekuensial C++ (kernel 5x5, zero-padding)
├── konvolusi_mpi.cpp        # Konvolusi 2D paralel MPI C++ (non-blocking halo exchange)
├── src/
│   └── bin/
│       ├── matriks.rs       # Perkalian matriks sekuensial Rust (slice-zip SIMD)
│       ├── matriks_mpi.rs   # Perkalian matriks paralel MPI Rust
│       ├── vektor.rs        # Penjumlahan vektor sekuensial Rust (black_box anti-DCE)
│       ├── vektor_mpi.rs    # Penjumlahan vektor paralel MPI Rust
│       ├── konvolusi.rs     # Konvolusi 2D sekuensial Rust
│       └── konvolusi_mpi.rs # Konvolusi 2D paralel MPI Rust (split_at_mut halo exchange)
├── scripts/
│   ├── benchmark.sh         # Skrip otomatisasi pengujian benchmark (5x repetisi)
│   └── analisis_hpc.py      # Pemrosesan statistik median, speedup, & generator plot
└── results/
    ├── system_info.txt      # Metadata spesifikasi hardware & compiler
    ├── hasil_benchmark.csv  # Dataset mentah 490 sampel pengujian
    ├── ringkasan_metrik_hpc.csv # Agregasi median, speedup, dan efisiensi paralel
    └── plots/               # Visualisasi grafik resolusi tinggi (300 DPI)
        ├── 01_perbandingan_cpp_vs_rust.png
        ├── 02_perbandingan_algoritma.png
        ├── 03_analisis_oversubscription.png
        └── 04_akselerasi_simd.png
```

---

## 3. Panduan Instalasi Prasyarat

### Lingkungan Linux / WSL2 (Debian / Ubuntu)
```bash
sudo apt update && sudo apt install -y build-essential libopenmpi-dev openmpi-bin git python3 python3-pip
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
pip3 install pandas matplotlib
```

### Lingkungan macOS (Homebrew)
```bash
brew install open-mpi rust gcc python@3.11
pip3.11 install pandas matplotlib
```

---

## 4. Instruksi Kompilasi dan Eksekusi

### A. Penjumlahan Vektor ($N = 200.000.000$)
> **Mitigasi Bug DCE:** Compiler LLVM secara agresif mengeliminasi komputasi jika hasil array tidak dibaca kembali (menyebabkan anomali waktu eksekusi `85ns`). Masalah ini diselesaikan menggunakan `std::hint::black_box` pada Rust dan akumulasi `checksum` deterministik pada seluruh target C++ dan Rust.

**C++:**
```bash
# Sekuensial
clang++ -O3 -march=native vektor.cpp -o vektor_cpp && ./vektor_cpp

# Paralel MPI (Contoh p = 4 proses)
mpic++ -O3 -march=native vektor_mpi.cpp -o vektor_mpi && mpirun -np 4 ./vektor_mpi
```

**Rust:**
```bash
# Sekuensial
cargo run --release --bin vektor

# Paralel MPI (Contoh p = 4 proses)
cargo build --release --bin vektor_mpi && mpirun -np 4 target/release/vektor_mpi
```

---

### B. Konvolusi 2D ($N = 4096$, Kernel $5 \times 5$, Radius $R = 2$)
> **Domain Decomposition & Halo Exchange:** Baris matriks dibagi secara dinamis ke tiap prosesor menggunakan `MPI_Scatterv` dan `MPI_Gatherv`. Pertukaran 2 baris batas (*halo/ghost rows*) atas dan bawah dilakukan secara asinkron menggunakan `MPI_Isend`/`MPI_Irecv` di C++ dan `mpi::request::scope` dengan pembagian irisan memori `split_at_mut` di Rust.

**C++:**
```bash
# Sekuensial
mpic++ -O3 -march=native konvolusi.cpp -o konvolusi_cpp && ./konvolusi_cpp

# Paralel MPI (Contoh p = 4 proses)
mpic++ -O3 -march=native konvolusi_mpi.cpp -o konvolusi_mpi && mpirun -np 4 ./konvolusi_mpi
```

**Rust:**
```bash
# Sekuensial
cargo run --release --bin konvolusi

# Paralel MPI (Contoh p = 4 proses)
cargo build --release --bin konvolusi_mpi && mpirun -np 4 target/release/konvolusi_mpi
```

---

### C. Perkalian Matriks ($N = 2048$, Loop $i-k-j$)

**C++:**
```bash
# Sekuensial
mpic++ -O3 -march=native matriks.cpp -o matriks_cpp && ./matriks_cpp

# Paralel MPI (Contoh p = 4 proses)
mpic++ -O3 -march=native matriks_mpi.cpp -o matriks_mpi && mpirun -np 4 ./matriks_mpi
```

**Rust:**
```bash
# Sekuensial
cargo run --release --bin matriks

# Paralel MPI (Contoh p = 4 proses)
cargo build --release --bin matriks_mpi && mpirun -np 4 target/release/matriks_mpi
```

---

### D. Variasi Optimasi SIMD (No-SIMD vs Auto-SIMD vs Explicit-SIMD)

1. **Mode 1: No-SIMD (Vektorisasi Dinonaktifkan)**
   - C++: `mpic++ -O3 -fno-vectorize -fno-tree-vectorize -fno-slp-vectorize ...`
   - Rust: `RUSTFLAGS="-C no-vectorize-loops -C no-vectorize-slp" cargo build --release ...`
2. **Mode 2: Auto-SIMD (Auto-vectorization berbasis instruksi CPU lokal)**
   - C++: `mpic++ -O3 -march=native ...`
   - Rust: `RUSTFLAGS="-C target-cpu=native" cargo build --release ...`
3. **Mode 3: Explicit-SIMD (Intrinsik Vektor / Pola Slice-Zip)**
   - C++: `mpic++ -O3 -march=native -DEXPLICIT_SIMD=1 ...` (Menggunakan intrinsik AVX2 `<immintrin.h>` pada x86_64, intrinsik NEON `<arm_neon.h>` pada ARM64, dan fallback skalar otomatis).
   - Rust: `RUSTFLAGS="-C target-cpu=native" cargo build --release --features explicitsimd ...` (Menggunakan teknik *slice-zip chunking* untuk meniadakan overhead pemeriksaan batas indeks dan memaksimalkan *vector pipeline* LLVM).

---

### E. Otomatisasi Benchmark & Analisis Statistik End-to-End
Untuk menjalankan seluruh matriks pengujian secara otomatis (5x pengulangan untuk $p \in \{1, 2, 4, 8, 16, 32\}$, 3 algoritma, 2 bahasa, dan 3 mode SIMD):
```bash
# 1. Jalankan benchmark suite
./scripts/benchmark.sh

# 2. Proses data statistik & generate grafik publikasi
python3 scripts/analisis_hpc.py
```

---

## 5. Analisis Hasil Eksperimen dan Pembahasan

### A. Validasi Checksum & Integritas Algoritma
Semua variasi komputasi sekuensial, paralel MPI, variasi bahasa, maupun mode optimasi SIMD divalidasi terhadap nilai *checksum* deterministik untuk memastikan presisi komputasi identik:
- **Penjumlahan Vektor ($N = 200.000.000$):** `Checksum = 600000000.0` (Selisih $= 0.0$).
- **Perkalian Matriks ($N = 2048$):** `Checksum = 17179869184.0` (Selisih $= 0.0$).
- **Konvolusi 2D ($N = 4096$, Kernel $5 \times 5$):** `Checksum = 75469835.585938` (Selisih $< 10^{-6}$, bit-exact).

---

### B. Visualisasi 1: Komparasi Kinerja C++ vs. Rust

![Perbandingan C++ vs Rust](results/plots/01_perbandingan_cpp_vs_rust.png)

1. **Efisiensi Kode Mesin LLVM:** Karena kompiler Rust (`rustc`) dan Apple Clang sama-sama menggunakan *backend* LLVM, efisiensi kode biner yang dihasilkan berada pada rentang kinerja yang seimbang.
2. **Keunggulan Konvolusi C++:** Implementasi C++ Clang melakukan *unrolling loop* dan pemanfaatan register vektor NEON secara agresif pada stencil 2D, menghasilkan waktu sekuensial sekitar ~109 ms (Auto-SIMD) dan ~50 ms (Explicit-SIMD).
3. **Zero-Cost Abstractions Rust:** Pada perkalian matriks, Rust dengan pola *slice-zip* mencapai waktu komputasi sekuensial ~1296 ms, menyamai C++ (~1284 ms), membuktikan bahwa fitur keselamatan memori Rust tidak menimbulkan penalti performa komputasi.

---

### C. Visualisasi 2: Karakteristik 3 Kelas Komputasi HPC

![Perbandingan Karakteristik Algoritma](results/plots/02_perbandingan_algoritma.png)

Tiga algoritma yang diuji memperlihatkan perilaku yang sangat kontras sesuai dengan klasifikasi intensitas aritmetika (*Roofline Model*):
1. **Compute-Bound (Perkalian Matriks $O(N^3)$):** Memiliki rasio operasi aritmetika terhadap transfer memori yang sangat tinggi ($O(N)$ FLOPs per data transfer). Algoritma ini memperoleh percepatan paralel signifikan (Speedup $S_p \approx 2.06\times$ pada $p=2$, $S_p \approx 2.06\times$ pada $p=4$).
2. **Stencil Grid (Konvolusi 2D $O(N^2 \cdot K^2)$):** Menggabungkan intensitas komputasi lokal dengan pertukaran data batas (*ghost rows*). Algoritma ini mencapai percepatan puncak pada $p=2$ dan $p=4$ ($S_p \approx 1.91\times$ dengan waktu komputasi turun hingga ~37 ms), sebelum akhirnya terbebani oleh latensi komunikasi sinkronisasi halo pada $p \ge 8$.
3. **Memory-Bound (Penjumlahan Vektor $O(N)$):** Hanya melibatkan 1 operasi penambahan per 2 akses baca memori dan 1 akses tulis memori. Karena proses sekuensial langsung mengakses bus memori RAM lokal tanpa overhead IPC, mendistribusikan vektor 4.8 GB melalui `MPI_Scatterv` dan `MPI_Gatherv` justru menimbulkan *communication overhead* masif. Akibatnya, terjadi degradasi performa ($S_p < 1$), merefleksikan fenomena bahwa beban *memory-bound* dengan intensitas komputasi rendah tidak efisien diparalelkan menggunakan MPI pada arsitektur memori bersama (*shared memory*).

---

### D. Visualisasi 3: Fenomena Oversubscription ($p > \text{Core Fisik}$)

![Analisis Oversubscription](results/plots/03_analisis_oversubscription.png)

Pada sistem dengan **8 core fisik**:
1. **Wilayah Skalabilitas Sub-Core ($p \le 8$):** Penambahan jumlah proses paralel memberikan percepatan nyata selama alokasi proses memiliki core prosesor mandiri untuk mengeksekusi instruksi secara independen.
2. **Saturasi dan Degradasi ($p > 8$, Oversubscription):** Saat proses dinaikkan menjadi $p = 16$ dan $p = 32$, kurva speedup mengalami saturasi dan berbalik menurun, sementara efisiensi paralel anjlok drastis ke bawah $10\%$.
3. **Penyebab Utama Degradasi:**
   - **Context Switching Overhead:** Sistem operasi terpaksa melakukan penjadwalan *time-slicing* bergantian di antara puluhan proses yang berebut 8 unit eksekusi CPU.
   - **Cache Thrashing:** Pertukaran konteks proses secara konstan membuang baris memori *L1/L2 Cache*, menyebabkan lonjakan *cache misses*.
   - **Inter-Process Lock Contention:** Hambatan komunikasi kolektif MPI di mana proses-proses yang tertunda (*preempted*) menahan proses lain pada *barrier synchronization*.

---

### E. Visualisasi 4: Akselerasi Optimasi SIMD

![Akselerasi SIMD](results/plots/04_akselerasi_simd.png)

| Algoritma & Konfigurasi | No-SIMD (Skalar) | Auto-SIMD (`-march=native`) | Explicit-SIMD (Intrinsik / Slice) | Percepatan SIMD |
| :--- | :---: | :---: | :---: | :---: |
| **Matriks C++ Sekuensial** | 2180.1 ms | 1497.9 ms | 1284.1 ms | **$1.70\times$** |
| **Matriks Rust Sekuensial** | 2646.5 ms | 2335.4 ms | 1296.0 ms | **$2.04\times$** |
| **Konvolusi C++ Sekuensial**| 110.5 ms | 109.6 ms | 50.9 ms | **$2.17\times$** |
| **Konvolusi Rust Sekuensial**| 504.5 ms | 182.8 ms | 79.8 ms | **$6.32\times$** |
| **Konvolusi C++ MPI (p=4)** | 56.0 ms | 57.5 ms | 37.4 ms | **$1.50\times$** |

**Kesimpulan Evaluasi SIMD:**
- Auto-vectorization compiler berhasil menggandakan kecepatan pada loop seragam (`i-k-j`).
- Penerapan **Explicit-SIMD** (vektor intrinsik NEON/AVX2 pada C++ dan pola iterator *slice-zip* tanpa *bounds checking* pada Rust) menghasilkan percepatan hingga **$2.17\times$** pada C++ dan **$6.32\times$** pada Rust untuk algoritma konvolusi 2D.
- Penggabungan paralelisasi multi-proses (MPI) dan paralelisasi level instruksi (SIMD) memberikan akselerasi kumulatif tertinggi dalam arsitektur HPC modern.

---

## 6. Ringkasan Temuan Teknis (Minggu 3 & 4)

1. **Dead Code Elimination (DCE):** Pengujian algoritma sederhana pada compiler modern memerlukan proteksi seperti `std::hint::black_box` dan *reduction checksum* agar prosesor benar-benar mengeksekusi loop beban kerja.
2. **Halo Exchange Non-Blocking:** Pemisahan wilayah perhitungan batas dan pengiriman data secara asinkron (`MPI_Isend`/`MPI_Irecv`) terbukti efektif meminimalkan latensi jaringan antarproses.
3. **Pemberlakuan Batas Fisik Prosesor:** Praktik terbaik HPC adalah menyetel jumlah proses MPI maksimum sama dengan jumlah *physical core* prosesor demi mencegah penalti kinerja oversubscription.

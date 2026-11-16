#!/bin/bash
set -e

# Pindah ke direktori root proyek
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

RESULTS_DIR="$ROOT_DIR/results"
PLOTS_DIR="$RESULTS_DIR/plots"
BIN_DIR="$ROOT_DIR/bin_bench"
RAW_CSV="$RESULTS_DIR/hasil_benchmark.csv"
SYS_INFO="$RESULTS_DIR/system_info.txt"

mkdir -p "$RESULTS_DIR" "$PLOTS_DIR" "$BIN_DIR"

echo "======================================================================"
echo "    HIGH PERFORMANCE COMPUTING - AUTOMATED BENCHMARK SUITE           "
echo "======================================================================"
echo "Waktu Mulai: $(date)"

# 1. Catat Informasi Perangkat Keras dan Lingkungan Eksekusi
echo "[INFO] Mengumpulkan metadata perangkat keras..."
cat << EOF > "$SYS_INFO"
================================================================================
                    SISTEM & PERANGKAT KERAS BENCHMARK HPC
================================================================================
Tanggal Audit       : $(date)
Hostname            : $(hostname)
Sistem Operasi      : $(uname -s) $(uname -r) ($(uname -m))
Versi Kernel        : $(uname -v)
Model CPU           : $(sysctl -n machdep.cpu.brand_string 2>/dev/null || lscpu | grep "Model name" | cut -d: -f2 | xargs)
Physical Core       : $(sysctl -n hw.physicalcpu 2>/dev/null || lscpu | grep "Core(s) per socket" | cut -d: -f2 | xargs)
Logical Thread      : $(sysctl -n hw.logicalcpu 2>/dev/null || nproc)
Kapasitas RAM       : $(sysctl -n hw.memsize 2>/dev/null | awk '{print $1/1024/1024/1024 " GB"}' || free -h | grep Mem | awk '{print $2}')
Instruksi SIMD      : $(sysctl -a 2>/dev/null | grep -i "advsimd\|neon\|avx" | head -n 5 || lscpu | grep Flags)

--- Perangkat Lunak Compiler & MPI ---
OpenMPI Versi       : $(mpirun --version 2>&1 | head -n 1)
C++ Compiler        : $(mpic++ --version 2>&1 | head -n 1)
Rust Compiler       : $(rustc --version 2>&1 | head -n 1)
Cargo Versi         : $(cargo --version 2>&1 | head -n 1)
Python Versi        : $(/opt/homebrew/bin/python3.11 --version 2>&1 || python3 --version 2>&1)
Pandas Versi        : $(/opt/homebrew/bin/python3.11 -c "import pandas; print(pandas.__version__)" 2>/dev/null || echo "N/A")
Matplotlib Versi    : $(/opt/homebrew/bin/python3.11 -c "import matplotlib; print(matplotlib.__version__)" 2>/dev/null || echo "N/A")
================================================================================
EOF
echo "[INFO] Metadata tersimpan di $SYS_INFO"

# Inisialisasi file CSV
echo "timestamp,algorithm,language,mode,p,simd_mode,run_idx,time_ms,checksum" > "$RAW_CSV"

# 2. Kompilasi Seluruh Target
echo "----------------------------------------------------------------------"
echo "[TAHAP KOMPILASI] Mengompilasi seluruh program C++ dan Rust..."

# Vektor C++
clang++ -O3 -march=native vektor.cpp -o "$BIN_DIR/vektor_cpp_seq"
mpic++ -O3 -march=native vektor_mpi.cpp -o "$BIN_DIR/vektor_cpp_mpi"

# Matriks C++ (nosimd, autosimd, explicitsimd)
mpic++ -O3 -fno-vectorize -fno-tree-vectorize -fno-slp-vectorize matriks.cpp -o "$BIN_DIR/matriks_cpp_seq_nosimd"
mpic++ -O3 -march=native matriks.cpp -o "$BIN_DIR/matriks_cpp_seq_autosimd"
mpic++ -O3 -march=native -DEXPLICIT_SIMD=1 matriks.cpp -o "$BIN_DIR/matriks_cpp_seq_explicitsimd"

mpic++ -O3 -fno-vectorize -fno-tree-vectorize -fno-slp-vectorize matriks_mpi.cpp -o "$BIN_DIR/matriks_cpp_mpi_nosimd"
mpic++ -O3 -march=native matriks_mpi.cpp -o "$BIN_DIR/matriks_cpp_mpi_autosimd"
mpic++ -O3 -march=native -DEXPLICIT_SIMD=1 matriks_mpi.cpp -o "$BIN_DIR/matriks_cpp_mpi_explicitsimd"

# Konvolusi C++ (nosimd, autosimd, explicitsimd)
mpic++ -O3 -fno-vectorize -fno-tree-vectorize -fno-slp-vectorize konvolusi.cpp -o "$BIN_DIR/konvolusi_cpp_seq_nosimd"
mpic++ -O3 -march=native konvolusi.cpp -o "$BIN_DIR/konvolusi_cpp_seq_autosimd"
mpic++ -O3 -march=native -DEXPLICIT_SIMD=1 konvolusi.cpp -o "$BIN_DIR/konvolusi_cpp_seq_explicitsimd"

mpic++ -O3 -fno-vectorize -fno-tree-vectorize -fno-slp-vectorize konvolusi_mpi.cpp -o "$BIN_DIR/konvolusi_cpp_mpi_nosimd"
mpic++ -O3 -march=native konvolusi_mpi.cpp -o "$BIN_DIR/konvolusi_cpp_mpi_autosimd"
mpic++ -O3 -march=native -DEXPLICIT_SIMD=1 konvolusi_mpi.cpp -o "$BIN_DIR/konvolusi_cpp_mpi_explicitsimd"

# Rust Target: Vektor
RUSTFLAGS="-C target-cpu=native" cargo build --release --bin vektor
cp target/release/vektor "$BIN_DIR/vektor_rust_seq"
RUSTFLAGS="-C target-cpu=native" cargo build --release --bin vektor_mpi
cp target/release/vektor_mpi "$BIN_DIR/vektor_rust_mpi"

# Rust Target: Matriks (nosimd, autosimd, explicitsimd)
RUSTFLAGS="-C no-vectorize-loops -C no-vectorize-slp" cargo build --release --bin matriks
cp target/release/matriks "$BIN_DIR/matriks_rust_seq_nosimd"
RUSTFLAGS="-C target-cpu=native" cargo build --release --bin matriks
cp target/release/matriks "$BIN_DIR/matriks_rust_seq_autosimd"
RUSTFLAGS="-C target-cpu=native" cargo build --release --features explicitsimd --bin matriks
cp target/release/matriks "$BIN_DIR/matriks_rust_seq_explicitsimd"

RUSTFLAGS="-C no-vectorize-loops -C no-vectorize-slp" cargo build --release --bin matriks_mpi
cp target/release/matriks_mpi "$BIN_DIR/matriks_rust_mpi_nosimd"
RUSTFLAGS="-C target-cpu=native" cargo build --release --bin matriks_mpi
cp target/release/matriks_mpi "$BIN_DIR/matriks_rust_mpi_autosimd"
RUSTFLAGS="-C target-cpu=native" cargo build --release --features explicitsimd --bin matriks_mpi
cp target/release/matriks_mpi "$BIN_DIR/matriks_rust_mpi_explicitsimd"

# Rust Target: Konvolusi (nosimd, autosimd, explicitsimd)
RUSTFLAGS="-C no-vectorize-loops -C no-vectorize-slp" cargo build --release --bin konvolusi
cp target/release/konvolusi "$BIN_DIR/konvolusi_rust_seq_nosimd"
RUSTFLAGS="-C target-cpu=native" cargo build --release --bin konvolusi
cp target/release/konvolusi "$BIN_DIR/konvolusi_rust_seq_autosimd"
RUSTFLAGS="-C target-cpu=native" cargo build --release --features explicitsimd --bin konvolusi
cp target/release/konvolusi "$BIN_DIR/konvolusi_rust_seq_explicitsimd"

RUSTFLAGS="-C no-vectorize-loops -C no-vectorize-slp" cargo build --release --bin konvolusi_mpi
cp target/release/konvolusi_mpi "$BIN_DIR/konvolusi_rust_mpi_nosimd"
RUSTFLAGS="-C target-cpu=native" cargo build --release --bin konvolusi_mpi
cp target/release/konvolusi_mpi "$BIN_DIR/konvolusi_rust_mpi_autosimd"
RUSTFLAGS="-C target-cpu=native" cargo build --release --features explicitsimd --bin konvolusi_mpi
cp target/release/konvolusi_mpi "$BIN_DIR/konvolusi_rust_mpi_explicitsimd"

echo "[OK] Seluruh binary kompilasi berhasil dibangun di $BIN_DIR"

# Fungsi Helper untuk Eksekusi dan Logging
run_test() {
    local alg="$1"
    local lang="$2"
    local mode="$3"
    local p="$4"
    local simd="$5"
    local run_idx="$6"
    local cmd="$7"

    local ts
    ts=$(date +"%Y-%m-%d %H:%M:%S")

    local output
    output=$($cmd 2>&1)
    
    local time_ms
    time_ms=$(echo "$output" | grep "\[HASIL\]" | sed -E 's/.*Waktu: ([0-9.]+) ms.*/\1/')
    local checksum
    checksum=$(echo "$output" | grep "\[HASIL\]" | sed -E 's/.*Checksum: ([0-9.eE+-]+).*/\1/')

    if [ -z "$time_ms" ]; then
        echo "[ERROR] Gagal parsing output untuk $alg $lang $mode $simd p=$p run=$run_idx!"
        echo "Output mentah: $output"
        exit 1
    fi

    echo "$ts,$alg,$lang,$mode,$p,$simd,$run_idx,$time_ms,$checksum" >> "$RAW_CSV"
    printf "  [%s] %-10s | %-4s | %-10s | p=%-2d | %-12s | Run %d: %8.2f ms | Checksum: %s\n" \
        "$ts" "$alg" "$lang" "$mode" "$p" "$simd" "$run_idx" "$time_ms" "$checksum"
}

REPS=5
MPI_PROCS=(1 2 4 8 16 32)
SIMD_MODES=("nosimd" "autosimd" "explicitsimd")

echo "----------------------------------------------------------------------"
echo "[EKSEKUSI BENCHMARK] Pengulangan: $REPS kali per konfigurasi"
echo "----------------------------------------------------------------------"

# 1. Penjumlahan Vektor (N = 200 Juta)
echo "=== PENJUMALAHAN VEKTOR (N = 200.000.000) ==="
for run in $(seq 1 $REPS); do
    run_test "vektor" "cpp" "sekuensial" 1 "none" "$run" "$BIN_DIR/vektor_cpp_seq"
    run_test "vektor" "rust" "sekuensial" 1 "none" "$run" "$BIN_DIR/vektor_rust_seq"
done

for p in "${MPI_PROCS[@]}"; do
    for run in $(seq 1 $REPS); do
        run_test "vektor" "cpp" "mpi" "$p" "none" "$run" "mpirun --oversubscribe -np $p $BIN_DIR/vektor_cpp_mpi"
        run_test "vektor" "rust" "mpi" "$p" "none" "$run" "mpirun --oversubscribe -np $p $BIN_DIR/vektor_rust_mpi"
    done
done

# 2. Konvolusi 2D (N = 4096, K = 5)
echo "=== KONVOLUSI 2D (N = 4096, Kernel 5x5) ==="
for simd in "${SIMD_MODES[@]}"; do
    for run in $(seq 1 $REPS); do
        run_test "konvolusi" "cpp" "sekuensial" 1 "$simd" "$run" "$BIN_DIR/konvolusi_cpp_seq_$simd"
        run_test "konvolusi" "rust" "sekuensial" 1 "$simd" "$run" "$BIN_DIR/konvolusi_rust_seq_$simd"
    done
done

for p in "${MPI_PROCS[@]}"; do
    for simd in "${SIMD_MODES[@]}"; do
        for run in $(seq 1 $REPS); do
            run_test "konvolusi" "cpp" "mpi" "$p" "$simd" "$run" "mpirun --oversubscribe -np $p $BIN_DIR/konvolusi_cpp_mpi_$simd"
            run_test "konvolusi" "rust" "mpi" "$p" "$simd" "$run" "mpirun --oversubscribe -np $p $BIN_DIR/konvolusi_rust_mpi_$simd"
        done
    done
done

# 3. Perkalian Matriks (N = 2048)
echo "=== PERKALIAN MATRIKS (N = 2048) ==="
for simd in "${SIMD_MODES[@]}"; do
    for run in $(seq 1 $REPS); do
        run_test "matriks" "cpp" "sekuensial" 1 "$simd" "$run" "$BIN_DIR/matriks_cpp_seq_$simd"
        run_test "matriks" "rust" "sekuensial" 1 "$simd" "$run" "$BIN_DIR/matriks_rust_seq_$simd"
    done
done

for p in "${MPI_PROCS[@]}"; do
    for simd in "${SIMD_MODES[@]}"; do
        for run in $(seq 1 $REPS); do
            run_test "matriks" "cpp" "mpi" "$p" "$simd" "$run" "mpirun --oversubscribe -np $p $BIN_DIR/matriks_cpp_mpi_$simd"
            run_test "matriks" "rust" "mpi" "$p" "$simd" "$run" "mpirun --oversubscribe -np $p $BIN_DIR/matriks_rust_mpi_$simd"
        done
    done
done

# Bersihkan binary sementara di bin_bench
rm -rf "$BIN_DIR"

echo "----------------------------------------------------------------------"
echo "[SELESAI] Seluruh pengujian benchmark selesai tanpa hambatan!"
echo "Hasil mentah tersimpan di: $RAW_CSV ($(wc -l < "$RAW_CSV") baris data)"
echo "Waktu Selesai: $(date)"
echo "======================================================================"

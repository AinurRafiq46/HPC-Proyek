#!/usr/bin/env python3
"""
Analisis Statistik & Visualisasi Kinerja High Performance Computing (HPC)
Memproses dataset hasil_benchmark.csv untuk menghitung Median, Speedup,
dan Efisiensi Paralel, serta menghasilkan grafik publikasi 300 DPI.
"""

import os
import re
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Konfigurasi Direktori
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
INPUT_CSV = os.path.join(RESULTS_DIR, "hasil_benchmark.csv")
SYS_INFO_TXT = os.path.join(RESULTS_DIR, "system_info.txt")
OUTPUT_SUMMARY_CSV = os.path.join(RESULTS_DIR, "ringkasan_metrik_hpc.csv")

os.makedirs(PLOTS_DIR, exist_ok=True)

# Konfigurasi Gaya Matplotlib
plt.rcParams['font.sans-serif'] = 'Helvetica, Arial, DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['grid.color'] = '#cccccc'
plt.rcParams['grid.linestyle'] = '--'
plt.rcParams['grid.alpha'] = 0.6


def parse_hardware_topology():
    phys_cores = 8
    log_threads = 8
    if os.path.exists(SYS_INFO_TXT):
        with open(SYS_INFO_TXT, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if "Physical Core" in line:
                    m = re.search(r"(\d+)", line.split(":", 1)[-1])
                    if m:
                        phys_cores = int(m.group(1))
                elif "Logical Thread" in line:
                    m = re.search(r"(\d+)", line.split(":", 1)[-1])
                    if m:
                        log_threads = int(m.group(1))
    return phys_cores, log_threads


PHYSICAL_CORES, LOGICAL_THREADS = parse_hardware_topology()


def draw_core_limits(ax, color_phys='#888888', label_phys=True):
    """Gambar garis vertikal batas Physical Core dan Logical Threads (bila > Physical Core)."""
    lbl_p = f"Physical Core Limit (p={PHYSICAL_CORES})" if label_phys else None
    ax.axvline(x=PHYSICAL_CORES, color=color_phys, linestyle='-.', linewidth=1.4, alpha=0.85, label=lbl_p)
    if LOGICAL_THREADS > PHYSICAL_CORES:
        lbl_t = f"Logical Threads (p={LOGICAL_THREADS})" if label_phys else None
        ax.axvline(x=LOGICAL_THREADS, color='#555555', linestyle=':', linewidth=1.0, alpha=0.75, label=lbl_t)


def load_and_process_data():
    if not os.path.exists(INPUT_CSV):
        print(f"[ERROR] File {INPUT_CSV} tidak ditemukan!")
        sys.exit(1)

    print(f"[INFO] Topologi Hardware Terbaca: {PHYSICAL_CORES} Physical Cores, {LOGICAL_THREADS} Logical Threads.")

    df = pd.read_csv(INPUT_CSV)
    print(f"[INFO] Membaca {len(df)} baris data pengujian mentah.")
    if df.empty:
        print("[ERROR] hasil_benchmark.csv masih kosong (0 baris). Pastikan ./scripts/benchmark.sh selesai tanpa error.")
        sys.exit(1)

    # Agregasi Statistik Median dari 5x pengulangan
    agg_dict = {
        'time_median_ms': ('time_ms', 'median'),
        'time_mean_ms': ('time_ms', 'mean'),
        'time_std_ms': ('time_ms', 'std'),
        'time_min_ms': ('time_ms', 'min'),
        'time_max_ms': ('time_ms', 'max'),
        'checksum': ('checksum', 'first'),
    }
    if 'comm_ms' in df.columns and 'compute_ms' in df.columns:
        agg_dict['comm_median_ms'] = ('comm_ms', 'median')
        agg_dict['compute_median_ms'] = ('compute_ms', 'median')

    summary = df.groupby(['algorithm', 'language', 'mode', 'p', 'simd_mode']).agg(**agg_dict).reset_index()

    if 'comm_median_ms' in summary.columns:
        summary['comm_pct'] = np.where(
            summary['time_median_ms'] > 0,
            (summary['comm_median_ms'] / summary['time_median_ms'] * 100.0).round(2),
            0.0,
        )

    # Dapatkan waktu dasar sekuensial (T_seq) untuk setiap algoritma, bahasa, dan variasi SIMD
    seq_map = {}
    for _, row in summary[summary['mode'] == 'sekuensial'].iterrows():
        key = (row['algorithm'], row['language'], row['simd_mode'])
        seq_map[key] = row['time_median_ms']

    # Hitung Speedup (S_p = T_seq / T_p) dan Efisiensi Paralel (E_p = S_p / p * 100%)
    speedups = []
    efficiencies = []

    for _, row in summary.iterrows():
        key = (row['algorithm'], row['language'], row['simd_mode'])
        t_seq = seq_map.get(key, row['time_median_ms'])
        t_p = row['time_median_ms']
        p = row['p']

        sp = t_seq / t_p if t_p > 0 else 1.0
        ep = (sp / p) * 100.0 if p > 0 else 100.0

        speedups.append(round(sp, 4))
        efficiencies.append(round(ep, 2))

    summary['speedup'] = speedups
    summary['efficiency_pct'] = efficiencies

    # Simpan ke CSV Ringkasan
    summary.to_csv(OUTPUT_SUMMARY_CSV, index=False)
    print(f"[INFO] Ringkasan metrik HPC tersimpan di: {OUTPUT_SUMMARY_CSV}")

    # Audit & Validasi Otomatis Checksum dan Speedup p=1
    warnings_found = 0
    for alg in summary['algorithm'].unique():
        sub_alg = summary[summary['algorithm'] == alg]
        checksums = pd.to_numeric(sub_alg['checksum'], errors='coerce').dropna().values
        if len(checksums) > 0:
            ref_chk = checksums[0]
            tol = max(1e-2, abs(ref_chk) * 1e-6)
            max_diff = np.max(np.abs(checksums - ref_chk))
            if max_diff > tol:
                print(f"[WARNING] Checksum berbeda pada algoritma '{alg}'! Max diff = {max_diff:.6f} (ref={ref_chk:.6f})")
                warnings_found += 1

    mpi_p1 = summary[(summary['mode'] == 'mpi') & (summary['p'] == 1)]
    for _, row in mpi_p1.iterrows():
        if row['speedup'] > 1.08:
            print(
                f"[WARNING] Speedup p=1 > 1.08 terdeteksi pada {row['algorithm']} ({row['language']}, {row['simd_mode']}): "
                f"speedup={row['speedup']:.4f} (efficiency={row['efficiency_pct']:.2f}%)"
            )
            warnings_found += 1

    if warnings_found == 0:
        print("[OK] Validasi otomatis lolos: seluruh checksum konsisten dan speedup p=1 berada dalam batas wajar (<= 1.08).")

    return summary


def plot_01_cpp_vs_rust(df):
    """Plot 1: Perbandingan Waktu Eksekusi dan Speedup C++ vs Rust (Auto-SIMD)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    procs = sorted(df[df['mode'] == 'mpi']['p'].unique().tolist())
    colors_cpp = {'matriks': '#1f77b4', 'konvolusi': '#2ca02c', 'vektor': '#d62728'}
    colors_rust = {'matriks': '#aec7e8', 'konvolusi': '#98df8a', 'vektor': '#ff9896'}

    # Subplot A: Waktu Eksekusi Matriks & Konvolusi MPI
    ax = axes[0]
    for alg in ['matriks', 'konvolusi']:
        sub_c = df[(df['algorithm'] == alg) & (df['language'] == 'cpp') &
                   (df['simd_mode'] == 'autosimd') & (df['mode'] == 'mpi')].sort_values('p')
        sub_r = df[(df['algorithm'] == alg) & (df['language'] == 'rust') &
                   (df['simd_mode'] == 'autosimd') & (df['mode'] == 'mpi')].sort_values('p')

        if not sub_c.empty:
            ax.plot(sub_c['p'], sub_c['time_median_ms'], marker='o', linewidth=2,
                    label=f"{alg.capitalize()} C++", color=colors_cpp[alg])
        if not sub_r.empty:
            ax.plot(sub_r['p'], sub_r['time_median_ms'], marker='s', linestyle='--', linewidth=2,
                    label=f"{alg.capitalize()} Rust", color=colors_rust[alg])

    draw_core_limits(ax)
    ax.set_title("(a) Waktu Eksekusi C++ vs. Rust (MPI, Auto-SIMD)", fontsize=12, fontweight='bold', pad=10)
    ax.set_xlabel("Jumlah Proses MPI (p)", fontsize=11)
    ax.set_ylabel("Waktu Eksekusi Median (ms)", fontsize=11)
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.set_xticks(procs)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.grid(True)
    ax.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=9)

    # Subplot B: Speedup Matriks & Konvolusi C++ vs Rust
    ax2 = axes[1]
    for alg in ['matriks', 'konvolusi']:
        sub_c = df[(df['algorithm'] == alg) & (df['language'] == 'cpp') &
                   (df['simd_mode'] == 'autosimd') & (df['mode'] == 'mpi')].sort_values('p')
        sub_r = df[(df['algorithm'] == alg) & (df['language'] == 'rust') &
                   (df['simd_mode'] == 'autosimd') & (df['mode'] == 'mpi')].sort_values('p')

        if not sub_c.empty:
            ax2.plot(sub_c['p'], sub_c['speedup'], marker='o', linewidth=2,
                     label=f"Speedup {alg.capitalize()} C++", color=colors_cpp[alg])
        if not sub_r.empty:
            ax2.plot(sub_r['p'], sub_r['speedup'], marker='s', linestyle='--', linewidth=2,
                     label=f"Speedup {alg.capitalize()} Rust", color=colors_rust[alg])

    ax2.plot(procs, procs, 'k:', label="Ideal Linear", alpha=0.7)
    draw_core_limits(ax2)

    ax2.set_title("(b) Speedup Relatif C++ vs. Rust", fontsize=12, fontweight='bold', pad=10)
    ax2.set_xlabel("Jumlah Proses MPI (p)", fontsize=11)
    ax2.set_ylabel("Speedup (Sp = T_seq / T_p)", fontsize=11)
    ax2.set_xscale('log', base=2)
    ax2.set_xticks(procs)
    ax2.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax2.grid(True)
    ax2.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=9)

    plt.tight_layout()
    outpath = os.path.join(PLOTS_DIR, "01_perbandingan_cpp_vs_rust.png")
    plt.savefig(outpath, dpi=300)
    plt.close()
    print("[PLOT] 01_perbandingan_cpp_vs_rust.png tersimpan.")


def plot_02_perbandingan_algoritma(df):
    """Plot 2: Perbandingan Karakteristik Tiga Algoritma (Memory-bound vs Stencil vs Compute-bound)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    procs = sorted(df[df['mode'] == 'mpi']['p'].unique().tolist())

    algs = {
        'vektor': ('Vektor (Memory-Bound)', '#d62728', '^', 'none'),
        'konvolusi': ('Konvolusi 2D (Stencil 30x)', '#2ca02c', 's', 'autosimd'),
        'matriks': ('Matriks i-k-j (Compute-Bound)', '#1f77b4', 'o', 'autosimd')
    }

    ax1 = axes[0]
    ax2 = axes[1]

    for alg, (label, color, marker, simd) in algs.items():
        sub = df[(df['algorithm'] == alg) & (df['language'] == 'cpp') &
                 (df['simd_mode'] == simd) & (df['mode'] == 'mpi')].sort_values('p')
        if not sub.empty:
            ax1.plot(sub['p'], sub['speedup'], marker=marker, linewidth=2.2, label=label, color=color)
            ax2.plot(sub['p'], sub['efficiency_pct'], marker=marker, linewidth=2.2, label=label, color=color)

    ax1.plot(procs, procs, 'k:', label="Ideal Linear (S=p)", alpha=0.7)
    draw_core_limits(ax1)

    ax1.set_title("(a) Kurva Speedup Berdasarkan Kelas Komputasi", fontsize=12, fontweight='bold', pad=10)
    ax1.set_xlabel("Jumlah Proses MPI (p)", fontsize=11)
    ax1.set_ylabel("Speedup (Sp)", fontsize=11)
    ax1.set_xscale('log', base=2)
    ax1.set_xticks(procs)
    ax1.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax1.grid(True)
    ax1.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=9)

    ax2.axhline(y=100, color='k', linestyle=':', label="Efisiensi Ideal (100%)", alpha=0.7)
    draw_core_limits(ax2)
    ax2.set_title("(b) Efisiensi Paralel (%): Skalabilitas Kuat", fontsize=12, fontweight='bold', pad=10)
    ax2.set_xlabel("Jumlah Proses MPI (p)", fontsize=11)
    ax2.set_ylabel("Efisiensi Paralel (%)", fontsize=11)
    ax2.set_xscale('log', base=2)
    ax2.set_xticks(procs)
    ax2.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax2.grid(True)
    ax2.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=9)

    plt.tight_layout()
    outpath = os.path.join(PLOTS_DIR, "02_perbandingan_algoritma.png")
    plt.savefig(outpath, dpi=300)
    plt.close()
    print("[PLOT] 02_perbandingan_algoritma.png tersimpan.")


def plot_03_oversubscription(df):
    """Plot 3: Analisis Perilaku Oversubscription (p > physical core limit)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    procs = sorted(df[df['mode'] == 'mpi']['p'].unique().tolist())
    max_p = max(procs) if procs else PHYSICAL_CORES

    sub_cpp = df[(df['algorithm'] == 'matriks') & (df['language'] == 'cpp') &
                 (df['simd_mode'] == 'autosimd') & (df['mode'] == 'mpi')].sort_values('p')
    sub_rust = df[(df['algorithm'] == 'matriks') & (df['language'] == 'rust') &
                  (df['simd_mode'] == 'autosimd') & (df['mode'] == 'mpi')].sort_values('p')

    # Subplot A: Speedup & Daerah Saturasi
    ax1 = axes[0]
    if max_p > PHYSICAL_CORES:
        ax1.axvspan(PHYSICAL_CORES, max_p, color='#ffe6e6', alpha=0.6, label="Daerah Oversubscription (p > Core Fisik)")
    ax1.plot(procs, procs, 'k:', label="Ideal Linear", alpha=0.7)

    if not sub_cpp.empty:
        ax1.plot(sub_cpp['p'], sub_cpp['speedup'], marker='o', color='#1f77b4', linewidth=2.5, label="Matriks C++")
    if not sub_rust.empty:
        ax1.plot(sub_rust['p'], sub_rust['speedup'], marker='s', color='#ff7f0e', linewidth=2.5, linestyle='--', label="Matriks Rust")

    ax1.axvline(x=PHYSICAL_CORES, color='#d62728', linestyle='--', linewidth=1.5, label=f"Batas Core Fisik ({PHYSICAL_CORES} Core)")
    if LOGICAL_THREADS > PHYSICAL_CORES:
        ax1.axvline(x=LOGICAL_THREADS, color='#555555', linestyle=':', linewidth=1.1, label=f"Batas Logical Threads ({LOGICAL_THREADS} Thread)")

    ax1.set_title("(a) Speedup vs. Kapasitas Core Fisik", fontsize=12, fontweight='bold', pad=10)
    ax1.set_xlabel("Jumlah Proses MPI (p)", fontsize=11)
    ax1.set_ylabel("Speedup (Sp)", fontsize=11)
    ax1.set_xscale('log', base=2)
    ax1.set_xticks(procs)
    ax1.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax1.grid(True)
    ax1.legend(frameon=True, facecolor='white', framealpha=0.9, loc='upper left', fontsize=9)

    # Subplot B: Penurunan Drastis Efisiensi Paralel
    ax2 = axes[1]
    if max_p > PHYSICAL_CORES:
        ax2.axvspan(PHYSICAL_CORES, max_p, color='#ffe6e6', alpha=0.6, label="Daerah Oversubscription")
    if not sub_cpp.empty:
        ax2.plot(sub_cpp['p'], sub_cpp['efficiency_pct'], marker='o', color='#1f77b4', linewidth=2.5, label="Efisiensi C++")
    if not sub_rust.empty:
        ax2.plot(sub_rust['p'], sub_rust['efficiency_pct'], marker='s', color='#ff7f0e', linewidth=2.5, linestyle='--', label="Efisiensi Rust")

    ax2.axvline(x=PHYSICAL_CORES, color='#d62728', linestyle='--', linewidth=1.5, label=f"Batas Core Fisik ({PHYSICAL_CORES} Core)")
    if LOGICAL_THREADS > PHYSICAL_CORES:
        ax2.axvline(x=LOGICAL_THREADS, color='#555555', linestyle=':', linewidth=1.1, label=f"Batas Logical Threads ({LOGICAL_THREADS} Thread)")

    ax2.set_title("(b) Penurunan Efisiensi Akibat Context Switching", fontsize=12, fontweight='bold', pad=10)
    ax2.set_xlabel("Jumlah Proses MPI (p)", fontsize=11)
    ax2.set_ylabel("Efisiensi Paralel (%)", fontsize=11)
    ax2.set_xscale('log', base=2)
    ax2.set_xticks(procs)
    ax2.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax2.grid(True)
    ax2.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=9)

    plt.tight_layout()
    outpath = os.path.join(PLOTS_DIR, "03_analisis_oversubscription.png")
    plt.savefig(outpath, dpi=300)
    plt.close()
    print("[PLOT] 03_analisis_oversubscription.png tersimpan.")


def plot_04_akselerasi_simd(df):
    """Plot 4: Evaluasi Akselerasi SIMD (No-SIMD vs Auto-SIMD vs Explicit-SIMD)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    simd_labels = ['nosimd', 'autosimd', 'explicitsimd']
    display_labels = ['No-SIMD\n(Skalar)', 'Auto-SIMD\n(-march=native)', 'Explicit-SIMD\n(Intrinsik / Slice-Zip)']

    # Pilih p referensi untuk bar MPI: gunakan PHYSICAL_CORES bila tersedia di data, fallback ke p=4
    avail_p = sorted(df[df['mode'] == 'mpi']['p'].unique().tolist())
    ref_p = 4 if 4 in avail_p else (avail_p[0] if avail_p else 4)
    core_note = f" | Core Fisik={PHYSICAL_CORES}" + (f", Thread={LOGICAL_THREADS}" if LOGICAL_THREADS > PHYSICAL_CORES else "")

    # Subplot A: Perkalian Matriks (Sekuensial & MPI)
    ax1 = axes[0]
    x = np.arange(len(simd_labels))
    width = 0.2

    cpp_seq = [df[(df['algorithm'] == 'matriks') & (df['language'] == 'cpp') &
                  (df['mode'] == 'sekuensial') & (df['simd_mode'] == m)]['time_median_ms'].values[0]
               for m in simd_labels]
    cpp_mpi = [df[(df['algorithm'] == 'matriks') & (df['language'] == 'cpp') &
                  (df['mode'] == 'mpi') & (df['p'] == ref_p) & (df['simd_mode'] == m)]['time_median_ms'].values[0]
               for m in simd_labels]
    rust_seq = [df[(df['algorithm'] == 'matriks') & (df['language'] == 'rust') &
                   (df['mode'] == 'sekuensial') & (df['simd_mode'] == m)]['time_median_ms'].values[0]
                for m in simd_labels]
    rust_mpi = [df[(df['algorithm'] == 'matriks') & (df['language'] == 'rust') &
                   (df['mode'] == 'mpi') & (df['p'] == ref_p) & (df['simd_mode'] == m)]['time_median_ms'].values[0]
                for m in simd_labels]

    ax1.bar(x - 1.5 * width, cpp_seq, width, label='C++ Sekuensial', color='#1f77b4')
    ax1.bar(x - 0.5 * width, cpp_mpi, width, label=f'C++ MPI (p={ref_p})', color='#aec7e8')
    ax1.bar(x + 0.5 * width, rust_seq, width, label='Rust Sekuensial', color='#ff7f0e')
    ax1.bar(x + 1.5 * width, rust_mpi, width, label=f'Rust MPI (p={ref_p})', color='#ffbb78')

    ax1.set_title(f"(a) Pengaruh SIMD pada Perkalian Matriks (N=4096{core_note})", fontsize=11.5, fontweight='bold', pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(display_labels, fontsize=10)
    ax1.set_ylabel("Waktu Eksekusi Median (ms)", fontsize=11)
    ax1.grid(True, axis='y')
    ax1.legend(frameon=True, facecolor='white', framealpha=0.9)

    # Subplot B: Konvolusi 2D (Sekuensial & MPI)
    ax2 = axes[1]
    k_cpp_seq = [df[(df['algorithm'] == 'konvolusi') & (df['language'] == 'cpp') &
                    (df['mode'] == 'sekuensial') & (df['simd_mode'] == m)]['time_median_ms'].values[0]
                 for m in simd_labels]
    k_cpp_mpi = [df[(df['algorithm'] == 'konvolusi') & (df['language'] == 'cpp') &
                    (df['mode'] == 'mpi') & (df['p'] == ref_p) & (df['simd_mode'] == m)]['time_median_ms'].values[0]
                 for m in simd_labels]
    k_rust_seq = [df[(df['algorithm'] == 'konvolusi') & (df['language'] == 'rust') &
                     (df['mode'] == 'sekuensial') & (df['simd_mode'] == m)]['time_median_ms'].values[0]
                  for m in simd_labels]
    k_rust_mpi = [df[(df['algorithm'] == 'konvolusi') & (df['language'] == 'rust') &
                     (df['mode'] == 'mpi') & (df['p'] == ref_p) & (df['simd_mode'] == m)]['time_median_ms'].values[0]
                  for m in simd_labels]

    ax2.bar(x - 1.5 * width, k_cpp_seq, width, label='C++ Sekuensial', color='#2ca02c')
    ax2.bar(x - 0.5 * width, k_cpp_mpi, width, label=f'C++ MPI (p={ref_p})', color='#98df8a')
    ax2.bar(x + 0.5 * width, k_rust_seq, width, label='Rust Sekuensial', color='#9467bd')
    ax2.bar(x + 1.5 * width, k_rust_mpi, width, label=f'Rust MPI (p={ref_p})', color='#c5b0d5')

    ax2.set_title("(b) Pengaruh SIMD pada Konvolusi 2D (N=4096, 30 Iterasi)", fontsize=11.5, fontweight='bold', pad=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(display_labels, fontsize=10)
    ax2.set_ylabel("Waktu Eksekusi Median (ms)", fontsize=11)
    ax2.grid(True, axis='y')
    ax2.legend(frameon=True, facecolor='white', framealpha=0.9)

    plt.tight_layout()
    outpath = os.path.join(PLOTS_DIR, "04_akselerasi_simd.png")
    plt.savefig(outpath, dpi=300)
    plt.close()
    print("[PLOT] 04_akselerasi_simd.png tersimpan.")


def main():
    print("======================================================================")
    print("    ANALISIS KINERJA & SKALABILITAS HIGH PERFORMANCE COMPUTING (HPC)  ")
    print("======================================================================")
    summary_df = load_and_process_data()
    plot_01_cpp_vs_rust(summary_df)
    plot_02_perbandingan_algoritma(summary_df)
    plot_03_oversubscription(summary_df)
    plot_04_akselerasi_simd(summary_df)
    print("======================================================================")
    print("[SELESAI] Analisis statistik dan 4 visualisasi plot berhasil dibuat!")


if __name__ == '__main__':
    main()

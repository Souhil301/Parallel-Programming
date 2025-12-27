"""
Plot Benchmark Results
"""

import csv
import matplotlib.pyplot as plt
import numpy as np
import os


def load_results(filename="../results/benchmark_results.csv"):
    """Load benchmark results from CSV."""
    results = []
    with open(filename, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["size"] = int(row["size"])
            row["processes"] = int(row["processes"])
            row["time"] = float(row["time"])
            row["score"] = int(row["score"])
            row["speedup"] = float(row["speedup"])
            row["efficiency"] = float(row["efficiency"])
            results.append(row)
    return results


def plot_performance(results, output_dir="../results"):
    """
    Create comprehensive performance plots.

    Parameters:
    -----------
    results : list of dict
        Benchmark results
    output_dir : str
        Directory to save plots
    """

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Get unique sizes
    sizes = sorted(set(r["size"] for r in results))

    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        "Smith-Waterman Parallel Performance Analysis", fontsize=16, fontweight="bold"
    )

    colors = ["#2E86AB", "#A23B72", "#F18F01", "#C73E1D"]

    # Plot 1: Execution Time vs Processes
    ax1 = axes[0, 0]
    for i, size in enumerate(sizes):
        size_data = [
            r
            for r in results
            if r["size"] == size and r["implementation"] == "parallel"
        ]
        if not size_data:
            continue

        processes = [r["processes"] for r in size_data]
        times = [r["time"] for r in size_data]

        ax1.plot(
            processes,
            times,
            "o-",
            label=f"{size}×{size}",
            color=colors[i % len(colors)],
            linewidth=2,
            markersize=8,
        )

    ax1.set_xlabel("Number of Processes", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Execution Time (seconds)", fontsize=11, fontweight="bold")
    ax1.set_title(
        "Execution Time vs Number of Processes", fontsize=12, fontweight="bold"
    )
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks([1, 2, 4, 8])

    # Plot 2: Speedup vs Processes
    ax2 = axes[0, 1]
    for i, size in enumerate(sizes):
        size_data = [
            r
            for r in results
            if r["size"] == size and r["implementation"] == "parallel"
        ]
        if not size_data:
            continue

        processes = [r["processes"] for r in size_data]
        speedups = [r["speedup"] for r in size_data]

        ax2.plot(
            processes,
            speedups,
            "o-",
            label=f"{size}×{size}",
            color=colors[i % len(colors)],
            linewidth=2,
            markersize=8,
        )

    # Add ideal speedup line
    max_proc = max(r["processes"] for r in results if r["implementation"] == "parallel")
    ax2.plot(
        [1, max_proc],
        [1, max_proc],
        "k--",
        label="Ideal (Linear)",
        linewidth=1.5,
        alpha=0.7,
    )

    ax2.set_xlabel("Number of Processes", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Speedup", fontsize=11, fontweight="bold")
    ax2.set_title("Speedup vs Number of Processes", fontsize=12, fontweight="bold")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks([1, 2, 4, 8])

    # Plot 3: Efficiency vs Processes
    ax3 = axes[1, 0]
    for i, size in enumerate(sizes):
        size_data = [
            r
            for r in results
            if r["size"] == size and r["implementation"] == "parallel"
        ]
        if not size_data:
            continue

        processes = [r["processes"] for r in size_data]
        efficiencies = [r["efficiency"] * 100 for r in size_data]

        ax3.plot(
            processes,
            efficiencies,
            "o-",
            label=f"{size}×{size}",
            color=colors[i % len(colors)],
            linewidth=2,
            markersize=8,
        )

    # Add ideal efficiency line (100%)
    ax3.axhline(
        y=100, color="k", linestyle="--", label="Ideal (100%)", linewidth=1.5, alpha=0.7
    )

    ax3.set_xlabel("Number of Processes", fontsize=11, fontweight="bold")
    ax3.set_ylabel("Efficiency (%)", fontsize=11, fontweight="bold")
    ax3.set_title(
        "Parallel Efficiency vs Number of Processes", fontsize=12, fontweight="bold"
    )
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.set_xticks([1, 2, 4, 8])
    ax3.set_ylim([0, 110])

    # Plot 4: Sequential vs Parallel Time Comparison
    ax4 = axes[1, 1]
    x_pos = np.arange(len(sizes))
    width = 0.15

    # Get sequential times
    seq_times = []
    for size in sizes:
        seq_result = next(
            (
                r
                for r in results
                if r["size"] == size and r["implementation"] == "sequential"
            ),
            None,
        )
        seq_times.append(seq_result["time"] if seq_result else 0)

    # Plot sequential
    ax4.bar(
        x_pos - 1.5 * width,
        seq_times,
        width,
        label="Sequential",
        color="#333333",
        alpha=0.8,
    )

    # Plot parallel versions
    process_counts = sorted(
        set(r["processes"] for r in results if r["implementation"] == "parallel")
    )
    for i, proc_count in enumerate(process_counts):
        par_times = []
        for size in sizes:
            par_result = next(
                (
                    r
                    for r in results
                    if r["size"] == size
                    and r["implementation"] == "parallel"
                    and r["processes"] == proc_count
                ),
                None,
            )
            par_times.append(par_result["time"] if par_result else 0)

        ax4.bar(
            x_pos + (i - 0.5) * width,
            par_times,
            width,
            label=f"{proc_count} proc",
            color=colors[i % len(colors)],
            alpha=0.8,
        )

    ax4.set_xlabel("Problem Size", fontsize=11, fontweight="bold")
    ax4.set_ylabel("Execution Time (seconds)", fontsize=11, fontweight="bold")
    ax4.set_title("Sequential vs Parallel Comparison", fontsize=12, fontweight="bold")
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels([f"{size}×{size}" for size in sizes])
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()

    # Save figure
    output_file = os.path.join(output_dir, "performance_analysis.png")
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    print(f" Plot saved to: {output_file}")

    plt.show()


def print_analysis_summary(results):
    """Print analysis summary with key findings."""

    print("\n" + "=" * 80)
    print("PERFORMANCE ANALYSIS SUMMARY")
    print("=" * 80)
    print()

    sizes = sorted(set(r["size"] for r in results))

    for size in sizes:
        print(f"Size: {size} × {size}")
        print("-" * 80)

        # Get sequential baseline
        seq_result = next(
            r
            for r in results
            if r["size"] == size and r["implementation"] == "sequential"
        )
        seq_time = seq_result["time"]

        print(f"Sequential baseline: {seq_time:.4f}s")
        print()

        # Get parallel results
        par_results = [
            r
            for r in results
            if r["size"] == size and r["implementation"] == "parallel"
        ]
        par_results.sort(key=lambda x: x["processes"])

        print(f"{'Processes':<12} {'Time (s)':<12} {'Speedup':<12} {'Efficiency':<12}")
        print("-" * 50)
        for r in par_results:
            print(
                f"{r['processes']:<12} {r['time']:<12.4f} {r['speedup']:<12.2f} {r['efficiency']*100:<11.1f}%"
            )

        # Find best configuration
        best_speedup_result = max(par_results, key=lambda x: x["speedup"])
        best_efficiency_result = max(par_results, key=lambda x: x["efficiency"])

        print()
        print(
            f"Best speedup: {best_speedup_result['speedup']:.2f}× with {best_speedup_result['processes']} processes"
        )
        print(
            f"Best efficiency: {best_efficiency_result['efficiency']*100:.1f}% with {best_efficiency_result['processes']} processes"
        )
        print()

    print("=" * 80)
    print("KEY OBSERVATIONS FOR ACP ANALYSIS:")
    print("=" * 80)
    print()
    print("1. SPEEDUP: Real but sublinear (< ideal)")
    print("   → Reason: Synchronization overhead (barrier after each diagonal)")
    print()
    print("2. EFFICIENCY: Decreases as processes increase")
    print("   → Reason: More processes = more synchronization overhead")
    print()
    print("3. LARGER PROBLEMS: Better efficiency expected")
    print("   → Reason: Computation time increases O(n²), overhead is constant")
    print()
    print("4. OPTIMAL: Usually 4-8 processes for this problem size")
    print("   → Trade-off between parallelism and overhead")
    print()
    print("=" * 80)


if __name__ == "__main__":
    print("\n")
    print("╔" + "=" * 78 + "╗")
    print("║" + " " * 23 + "PERFORMANCE VISUALIZATION" + " " * 31 + "║")
    print("║" + " " * 30 + "ACP Project" + " " * 37 + "║")
    print("╚" + "=" * 78 + "╝")
    print()

    # Load results
    try:
        results = load_results()
        print(f" Loaded {len(results)} benchmark results")
        print()

        # Create plots
        print("Creating performance plots...")
        plot_performance(results)
        print()

        # Print analysis
        print_analysis_summary(results)

    except FileNotFoundError:
        print("  ERROR: benchmark_results.csv not found!")
        print("  Please run benchmark.py first to generate results.")
        print()

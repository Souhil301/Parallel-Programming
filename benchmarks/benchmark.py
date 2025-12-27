"""
Comprehensive Benchmarking Suite for Smith-Waterman
"""

import sys
import os
import time
import csv
from multiprocessing import cpu_count

# Add paths for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sequential.sw_sequential import smith_waterman_sequential, generate_random_sequence
from parallel.sw_multiprocessing import smith_waterman_parallel


def benchmark_sequential(seq_a, seq_b, repeats=3):
    """
    Benchmark sequential implementation.

    Parameters:
    -----------
    seq_a, seq_b : str
        Input sequences
    repeats : int
        Number of times to repeat (take minimum)

    Returns:
    --------
    best_time : float
        Best execution time
    score : int
        Alignment score
    """
    times = []
    score = None

    for _ in range(repeats):
        start = time.perf_counter()
        score, _ = smith_waterman_sequential(seq_a, seq_b)
        end = time.perf_counter()
        times.append(end - start)

    return min(times), score


def benchmark_parallel(seq_a, seq_b, num_processes, repeats=3):
    """
    Benchmark parallel implementation.

    Parameters:
    -----------
    seq_a, seq_b : str
        Input sequences
    num_processes : int
        Number of processes to use
    repeats : int
        Number of times to repeat (take minimum)

    Returns:
    --------
    best_time : float
        Best execution time
    score : int
        Alignment score
    """
    times = []
    score = None

    for _ in range(repeats):
        start = time.perf_counter()
        score, _ = smith_waterman_parallel(seq_a, seq_b, num_processes)
        end = time.perf_counter()
        times.append(end - start)

    return min(times), score


def run_full_benchmark(sizes, process_counts, repeats=3):
    """
    Run complete benchmark suite.

    Parameters:
    -----------
    sizes : list of int
        Sequence sizes to test
    process_counts : list of int
        Process counts to test
    repeats : int
        Repetitions per configuration

    Returns:
    --------
    results : list of dict
        Benchmark results
    """
    results = []
    total_tests = len(sizes) * (1 + len(process_counts))
    test_num = 0

    print("=" * 80)
    print("COMPREHENSIVE BENCHMARK SUITE")
    print("=" * 80)
    print(f"Sizes to test: {sizes}")
    print(f"Process counts: {process_counts}")
    print(f"Repeats per test: {repeats}")
    print(f"Total tests: {total_tests}")
    print("=" * 80)
    print()

    for size in sizes:
        print(f"\n{'='*80}")
        print(f"TESTING SIZE: {size} × {size}")
        print(f"{'='*80}")

        # Generate sequences (same for all tests at this size)
        print(f"Generating random sequences of length {size}...")
        seq_a = generate_random_sequence(size, seed=size)
        seq_b = generate_random_sequence(size, seed=size + 1)
        print(f" Sequences generated\n")

        # Sequential baseline
        test_num += 1
        print(f"[{test_num}/{total_tests}] Running SEQUENTIAL (baseline)...")
        seq_time, seq_score = benchmark_sequential(seq_a, seq_b, repeats)

        result = {
            "size": size,
            "implementation": "sequential",
            "processes": 1,
            "time": seq_time,
            "score": seq_score,
            "speedup": 1.0,
            "efficiency": 1.0,
        }
        results.append(result)

        print(f"  Time: {seq_time:.4f}s | Score: {seq_score}")
        print()

        # Parallel versions
        for num_proc in process_counts:
            test_num += 1
            print(
                f"[{test_num}/{total_tests}] Running PARALLEL with {num_proc} processes..."
            )
            par_time, par_score = benchmark_parallel(seq_a, seq_b, num_proc, repeats)

            # Calculate metrics
            speedup = seq_time / par_time
            efficiency = speedup / num_proc

            result = {
                "size": size,
                "implementation": "parallel",
                "processes": num_proc,
                "time": par_time,
                "score": par_score,
                "speedup": speedup,
                "efficiency": efficiency,
            }
            results.append(result)

            print(
                f"  Time: {par_time:.4f}s | Score: {par_score} | "
                f"Speedup: {speedup:.2f}× | Efficiency: {efficiency*100:.1f}%"
            )

            # Verify correctness
            if par_score != seq_score:
                print(
                    f"  ⚠ WARNING: Score mismatch! Sequential={seq_score}, Parallel={par_score}"
                )

            print()

    return results


def save_results_csv(results, filename="../results/benchmark_results.csv"):
    """Save benchmark results to CSV."""

    # Ensure results directory exists
    os.makedirs(os.path.dirname(filename), exist_ok=True)

    # Write CSV
    with open(filename, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "size",
                "implementation",
                "processes",
                "time",
                "score",
                "speedup",
                "efficiency",
            ],
        )
        writer.writeheader()
        writer.writerows(results)

    print(f" Results saved to: {filename}")


def print_summary_table(results):
    """Print a summary table of results."""

    print("\n" + "=" * 80)
    print("BENCHMARK SUMMARY")
    print("=" * 80)
    print()

    # Group by size
    sizes = sorted(set(r["size"] for r in results))

    for size in sizes:
        size_results = [r for r in results if r["size"] == size]

        print(f"Size: {size} × {size}")
        print("-" * 80)
        print(
            f"{'Impl':<12} {'Processes':<10} {'Time (s)':<12} {'Speedup':<10} {'Efficiency':<12} {'Score'}"
        )
        print("-" * 80)

        for r in size_results:
            impl = r["implementation"][:10]
            print(
                f"{impl:<12} {r['processes']:<10} {r['time']:<12.4f} "
                f"{r['speedup']:<10.2f} {r['efficiency']*100:<11.1f}% {r['score']}"
            )

        print()


if __name__ == "__main__":
    print("\n")
    print("╔" + "=" * 78 + "╗")
    print("║" + " " * 20 + "SMITH-WATERMAN BENCHMARK SUITE" + " " * 28 + "║")
    print("║" + " " * 30 + "ACP Project" + " " * 37 + "║")
    print("╚" + "=" * 78 + "╝")
    print()

    # Detect available cores
    num_cores = cpu_count()
    print(f"System: {num_cores} CPU cores detected")

    sizes = [500, 1000]

    if num_cores >= 8:
        process_counts = [1, 2, 4, 8]
    elif num_cores >= 4:
        process_counts = [1, 2, 4]
    else:
        process_counts = [1, 2]

    print("Configuration:")
    print(f"  Sizes: {sizes}")
    print(f"  Process counts: {process_counts}")
    print(f"  Repeats per test: 3 (taking minimum time)")
    print()

    input("Press ENTER to start benchmarking (this will take several minutes)...")
    print()

    # Run benchmark
    start_total = time.time()
    results = run_full_benchmark(sizes, process_counts, repeats=3)
    end_total = time.time()

    # Save results
    save_results_csv(results)

    # Print summary
    print_summary_table(results)

    print("=" * 80)
    print("BENCHMARK COMPLETE")
    print("=" * 80)
    print(f"Total time: {end_total - start_total:.1f} seconds")
    print(f"Results saved to: ../results/benchmark_results.csv")
    print()
    print("Next step: Generate plots and analyze with Amdahl's Law")
    print("=" * 80)

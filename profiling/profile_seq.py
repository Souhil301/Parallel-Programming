"""
Profiling Script for Sequential Smith-Waterman
"""

import cProfile
import pstats
import io
import sys
import os

# Add parent directory to path to import sequential module
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sequential.sw_sequential import smith_waterman_sequential, generate_random_sequence


def profile_smith_waterman(size):
    """
    Profile Smith-Waterman execution for a given size.

    Parameters:
    -----------
    size : int
        Size of sequences to align (will create size x size problem)
    """
    print("=" * 70)
    print(f"PROFILING: Smith-Waterman {size}×{size}")
    print("=" * 70)
    print()

    # Generate test sequences
    seq_a = generate_random_sequence(size)
    seq_b = generate_random_sequence(size)

    # Create profiler
    profiler = cProfile.Profile()

    # Run with profiling
    profiler.enable()
    score, matrix = smith_waterman_sequential(seq_a, seq_b)
    profiler.disable()

    # Print results
    print(f"Alignment Score: {score}")
    print(f"Matrix Size: {matrix.shape}")
    print()

    # Create stats object
    stats = pstats.Stats(profiler)

    # Sort by cumulative time and print top functions
    print("=" * 70)
    print("TOP 10 FUNCTIONS BY CUMULATIVE TIME")
    print("=" * 70)
    stats.sort_stats("cumulative")
    stats.print_stats(10)

    print()
    print("=" * 70)
    print("ANALYSIS: Function Call Breakdown")
    print("=" * 70)

    # Get total time
    total_time = sum(stat[2] for stat in stats.stats.values())

    # Print detailed breakdown
    stats_list = [(func, stat) for func, stat in stats.stats.items()]
    stats_list.sort(key=lambda x: x[1][2], reverse=True)  # Sort by cumtime

    print(f"\n{'Function':<50} {'Time (s)':<12} {'% of Total':<12} {'Calls'}")
    print("-" * 90)

    for func, stat in stats_list[:10]:
        func_name = f"{func[0]}:{func[1]}({func[2]})"
        time_spent = stat[2]
        percent = (time_spent / total_time) * 100 if total_time > 0 else 0
        calls = stat[0]
        print(f"{func_name:<50} {time_spent:<12.4f} {percent:<12.2f} {calls}")

    print()
    print("=" * 70)
    print("KEY OBSERVATIONS")
    print("=" * 70)

    # Find smith_waterman_sequential function
    sw_time = 0
    for func, stat in stats.stats.items():
        if "smith_waterman_sequential" in str(func):
            sw_time = stat[2]
            break

    if sw_time > 0:
        percent_sw = (sw_time / total_time) * 100
        print(
            f" smith_waterman_sequential takes {sw_time:.4f}s ({percent_sw:.1f}% of total)"
        )
        print(f" This is the matrix filling loop (the nested for loops)")
        print(f" This is our parallelization target!")

    print()
    print("=" * 70)
    print("CONCLUSION")
    print("=" * 70)
    print("The matrix filling dominates execution time.")
    print("This justifies parallelizing the nested loop computation.")
    print("=" * 70)
    print()


if __name__ == "__main__":
    print("\n")
    print("╔" + "=" * 68 + "╗")
    print("║" + " " * 15 + "SMITH-WATERMAN PROFILING ANALYSIS" + " " * 20 + "║")
    print("║" + " " * 20 + "ACP Project - Step 3" + " " * 27 + "║")
    print("╚" + "=" * 68 + "╝")
    print()

    # Profile different sizes
    sizes = [500]  # Focus on our main benchmark size

    for size in sizes:
        profile_smith_waterman(size)
        print("\n\n")

    print("=" * 70)
    print("PROFILING COMPLETE")
    print("=" * 70)
    print()
    print("Next step: Design and implement parallel version using multiprocessing")
    print("Target: The nested loop that fills the matrix H[i][j]")
    print()

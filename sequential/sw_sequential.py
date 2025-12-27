"""
Sequential Smith-Waterman Algorithm
"""

import numpy as np
import time


def smith_waterman_sequential(seq_a, seq_b, match=3, mismatch=-3, gap=-2):
    """
    Sequential Smith-Waterman algorithm for local sequence alignment.

    Parameters:
    -----------
    seq_a : str
        First sequence
    seq_b : str
        Second sequence
    match : int
        Score for matching characters (default: 3)
    mismatch : int
        Penalty for mismatching characters (default: -3)
    gap : int
        Penalty for gaps (default: -2)

    Returns:
    --------
    score : int
        Maximum alignment score found
    matrix : np.ndarray
        The complete scoring matrix H
    """
    n = len(seq_a)
    m = len(seq_b)

    # Initialize matrix with zeros
    # H[i][j] = best local alignment score ending at (i,j)
    H = np.zeros((n + 1, m + 1), dtype=np.int32)

    max_score = 0

    # Fill matrix using DP recurrence
    # This is the computational bottleneck (O(n*m))
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            # Calculate match/mismatch score
            if seq_a[i - 1] == seq_b[j - 1]:
                diagonal = H[i - 1][j - 1] + match
            else:
                diagonal = H[i - 1][j - 1] + mismatch

            # Calculate gap scores
            up = H[i - 1][j] + gap
            left = H[i][j - 1] + gap

            # Smith-Waterman: can reset to 0 (local alignment)
            H[i][j] = max(0, diagonal, up, left)

            # Track maximum score (optional, for finding best alignment)
            if H[i][j] > max_score:
                max_score = H[i][j]

    return max_score, H


def generate_random_sequence(length, alphabet="ACGT", seed=None):
    """Generate a random DNA sequence."""
    import random

    if seed is not None:
        random.seed(seed)
    return "".join(random.choice(alphabet) for _ in range(length))


def run_timed_alignment(seq_a, seq_b):
    """
    Run Smith-Waterman and measure execution time.

    Returns:
    --------
    score : int
        Alignment score
    elapsed_time : float
        Execution time in seconds
    """
    start = time.perf_counter()
    score, matrix = smith_waterman_sequential(seq_a, seq_b)
    end = time.perf_counter()

    elapsed_time = end - start

    return score, elapsed_time, matrix


if __name__ == "__main__":
    print("=" * 60)
    print("Smith-Waterman Sequential Implementation")
    print("ACP Project - Baseline")
    print("=" * 60)
    print()

    # Test 1: Small example for correctness
    print("TEST 1: Small sequences (correctness check)")
    print("-" * 60)
    seq_a = "ACGT"
    seq_b = "CGTA"
    score, elapsed, matrix = run_timed_alignment(seq_a, seq_b)

    print(f"Sequence A: {seq_a}")
    print(f"Sequence B: {seq_b}")
    print(f"Score: {score}")
    print(f"Time: {elapsed:.6f} seconds")
    print(f"\nMatrix:\n{matrix}")
    print()

    # Test 2: Medium sequences
    print("TEST 2: Medium sequences (100x100)")
    print("-" * 60)
    seq_a = generate_random_sequence(100)
    seq_b = generate_random_sequence(100)
    score, elapsed, _ = run_timed_alignment(seq_a, seq_b)

    print(f"Sequence lengths: {len(seq_a)} x {len(seq_b)}")
    print(f"Score: {score}")
    print(f"Time: {elapsed:.6f} seconds")
    print()

    # Test 3: Larger sequences for timing
    print("TEST 3: Timing benchmark")
    print("-" * 60)

    sizes = [100, 200, 500, 1000]

    for size in sizes:
        seq_a = generate_random_sequence(size)
        seq_b = generate_random_sequence(size)
        score, elapsed, _ = run_timed_alignment(seq_a, seq_b)

        print(f"Size: {size}x{size} | Time: {elapsed:.4f}s | Score: {score}")

    print()
    print("=" * 60)
    print("Sequential baseline complete!")
    print("=" * 60)

"""
Parallel Smith-Waterman Algorithm using Multiprocessing
"""

import numpy as np
import time
from multiprocessing import Process, Array, Barrier, cpu_count, Lock
import ctypes


def get_diagonal_cells(k, n, m):
    """
    Get all cells (i,j) in anti-diagonal k where i+j=k.

    Parameters:
    -----------
    k : int
        Diagonal index
    n : int
        Number of rows (len(seq_a))
    m : int
        Number of columns (len(seq_b))

    Returns:
    --------
    cells : list of (int, int)
        List of (i,j) coordinates in this diagonal
    """
    cells = []

    # For diagonal k, we have i + j = k
    # Valid range: 1 <= i <= n and 1 <= j <= m
    for i in range(max(1, k - m), min(n, k) + 1):
        j = k - i
        if 1 <= j <= m:
            cells.append((i, j))

    return cells


def worker_process(
    process_id,
    num_processes,
    n,
    m,
    seq_a,
    seq_b,
    shared_matrix,
    barrier,
    match,
    mismatch,
    gap,
):
    """
    Worker process for parallel Smith-Waterman.

    Parameters:
    -----------
    process_id : int
        ID of this process (0 to num_processes-1)
    num_processes : int
        Total number of processes
    n, m : int
        Sequence lengths
    seq_a, seq_b : str
        Input sequences
    shared_matrix : multiprocessing.Array
        Shared memory matrix (flattened)
    barrier : multiprocessing.Barrier
        Synchronization barrier
    match, mismatch, gap : int
        Scoring parameters
    """

    # Note: This creates a view, not a copy, so writes affect shared memory
    H = np.frombuffer(shared_matrix.get_obj(), dtype=np.int32).reshape((n + 1, m + 1))

    # Process each diagonal
    # Diagonals range from k=0 to k=n+m
    # Cell [i,j] is on diagonal k = i+j
    # Last cell [n,m] is on diagonal k = n+m

    for k in range(2, n + m + 1):  # Start from k=2 (first row/col are zeros)
        # Get all cells in this diagonal
        cells = get_diagonal_cells(k, n, m)

        # Distribute cells among processes using round-robin
        my_cells = [
            cells[i] for i in range(len(cells)) if i % num_processes == process_id
        ]

        # Compute assigned cells
        for i, j in my_cells:
            # Get character match/mismatch score
            if seq_a[i - 1] == seq_b[j - 1]:
                diagonal = H[i - 1, j - 1] + match
            else:
                diagonal = H[i - 1, j - 1] + mismatch

            # Get gap scores
            up = H[i - 1, j] + gap
            left = H[i, j - 1] + gap

            # Smith-Waterman: can reset to 0
            value = max(0, diagonal, up, left)
            H[i, j] = value

        # CRITICAL: Wait for all processes to finish this diagonal
        # before moving to the next one
        barrier.wait()


def smith_waterman_parallel(
    seq_a, seq_b, num_processes=None, match=3, mismatch=-3, gap=-2
):
    """
    Parallel Smith-Waterman using wavefront (anti-diagonal) parallelism.

    Parameters:
    -----------
    seq_a, seq_b : str
        Input sequences
    num_processes : int or None
        Number of parallel processes (default: CPU count)
    match, mismatch, gap : int
        Scoring parameters

    Returns:
    --------
    score : int
        Maximum alignment score
    matrix : np.ndarray
        Complete scoring matrix
    """

    # Set number of processes
    if num_processes is None:
        num_processes = cpu_count()

    n = len(seq_a)
    m = len(seq_b)

    # Create shared memory matrix (flattened)
    # Use ctypes c_int32 to match numpy int32
    shared_matrix = Array(ctypes.c_int32, (n + 1) * (m + 1))

    # Initialize to zeros (already done by default)
    H_init = np.frombuffer(shared_matrix.get_obj(), dtype=np.int32).reshape(
        (n + 1, m + 1)
    )
    H_init[:, :] = 0

    # Create synchronization barrier
    # num_processes workers will synchronize at this barrier
    barrier = Barrier(num_processes)

    # Create worker processes
    processes = []
    for process_id in range(num_processes):
        p = Process(
            target=worker_process,
            args=(
                process_id,
                num_processes,
                n,
                m,
                seq_a,
                seq_b,
                shared_matrix,
                barrier,
                match,
                mismatch,
                gap,
            ),
        )
        processes.append(p)
        p.start()

    # Wait for all processes to complete
    for p in processes:
        p.join()

    # Convert shared memory back to numpy matrix
    matrix = (
        np.frombuffer(shared_matrix.get_obj(), dtype=np.int32)
        .reshape((n + 1, m + 1))
        .copy()
    )

    # Find maximum score
    max_score = np.max(matrix)

    return max_score, matrix


def generate_random_sequence(length, alphabet="ACGT", seed=None):
    """Generate a random DNA sequence."""
    import random

    if seed is not None:
        random.seed(seed)
    return "".join(random.choice(alphabet) for _ in range(length))


def run_timed_parallel_alignment(seq_a, seq_b, num_processes):
    """
    Run parallel Smith-Waterman and measure time.

    Returns:
    --------
    score : int
        Alignment score
    elapsed_time : float
        Execution time in seconds
    matrix : np.ndarray
        Scoring matrix
    """
    start = time.perf_counter()
    score, matrix = smith_waterman_parallel(seq_a, seq_b, num_processes)
    end = time.perf_counter()

    elapsed_time = end - start
    return score, elapsed_time, matrix


if __name__ == "__main__":
    print("=" * 70)
    print("Smith-Waterman PARALLEL Implementation")
    print("ACP Project - Multiprocessing with Wavefront Parallelism")
    print("=" * 70)
    print()

    # Detect CPU cores
    num_cores = cpu_count()
    print(f"System detected: {num_cores} CPU cores")
    print()

    # Test 1: Correctness check (compare with sequential)
    print("TEST 1: Correctness Verification")
    print("-" * 70)

    # Import sequential version for comparison
    import sys
    import os

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from sequential.sw_sequential import smith_waterman_sequential

    # Use same seed for reproducible test
    seq_a = generate_random_sequence(100, seed=42)
    seq_b = generate_random_sequence(100, seed=43)

    print("Running sequential version...")
    score_seq, matrix_seq = smith_waterman_sequential(seq_a, seq_b)

    print("Running parallel version (2 processes)...")
    score_par, matrix_par = smith_waterman_parallel(seq_a, seq_b, num_processes=2)

    print(f"\nSequential score: {score_seq}")
    print(f"Parallel score:   {score_par}")

    # Check if matrices match
    matrices_match = np.array_equal(matrix_seq, matrix_par)
    print(f"Matrices match:   {matrices_match}")

    # If they don't match, show details
    if not matrices_match:
        diff = np.abs(matrix_seq - matrix_par)
        max_diff = np.max(diff)
        num_diff = np.sum(diff > 0)
        print(f"\nDifference details:")
        print(f"  Max difference: {max_diff}")
        print(f"  Cells different: {num_diff} out of {matrix_seq.size}")
        print(f"  Locations: {np.argwhere(diff > 0)[:5]}")  # Show first 5
        print("\nTrying with 4 processes...")
        score_par4, matrix_par4 = smith_waterman_parallel(seq_a, seq_b, num_processes=4)
        matrices_match_4 = np.array_equal(matrix_seq, matrix_par4)
        print(f"Score (4 proc): {score_par4}, Match: {matrices_match_4}")

    if score_seq == score_par and matrices_match:
        print(" CORRECTNESS VERIFIED: Parallel matches sequential!")
    else:
        print("  WARNING: Results may differ - investigating...")

    print()

    # Test 2: Parallel speedup test
    print("TEST 2: Parallel Performance (500×500)")
    print("-" * 70)

    seq_a = generate_random_sequence(500, seed=100)
    seq_b = generate_random_sequence(500, seed=101)

    # Test with different process counts
    process_counts = (
        [1, 2, 4, 8] if num_cores >= 8 else [1, 2, 4] if num_cores >= 4 else [1, 2]
    )

    for num_proc in process_counts:
        score, elapsed, _ = run_timed_parallel_alignment(seq_a, seq_b, num_proc)
        print(f"Processes: {num_proc} | Time: {elapsed:.4f}s | Score: {score}")

    print()
    print("=" * 70)
    print("Parallel implementation test complete!")
    print("=" * 70)
    print()
    print("Next step: Full benchmarking suite")

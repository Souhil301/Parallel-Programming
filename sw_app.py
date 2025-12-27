#!/usr/bin/env python3

import sys
import os
import time
from multiprocessing import cpu_count

# Add paths for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "sequential"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "parallel"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "profiling"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "benchmarks"))

from sequential.sw_sequential import smith_waterman_sequential, generate_random_sequence
from parallel.sw_multiprocessing import smith_waterman_parallel
import profiling.profile_seq as profiler
import benchmarks.benchmark as benchmark_module
import benchmarks.plot_results as plotter


# ANSI Color codes
class Colors:
    WHITE = "\033[97m"
    HEADER = "\033[95m"
    BLUE = "\033[94m"
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    BOLD = "\033[1m"
    UNDERLINE = "\033[4m"
    END = "\033[0m"


def clear_screen():
    """Clear terminal screen."""
    os.system("clear" if os.name != "nt" else "cls")


def print_logo():
    """Print application logo with authors' initials."""
    logo = f"""
{Colors.CYAN}{Colors.BOLD}
    ╔════════════════════════════════════════════════════════════════════════════════╗
    ║                                                                                ║
    ║             ███╗   ███╗███╗   ███╗        ██████╗ ██████╗                      ║
    ║             ████╗ ████║████╗ ████║        ██╔══██╗██╔══██╗                     ║
    ║             ██╔████╔██║██╔████╔██║        ██████╔╝██████╔╝                     ║
    ║             ██║╚██╔╝██║██║╚██╔╝██║        ██╔══██╗██╔══██╗                     ║
    ║             ██║ ╚═╝ ██║██║ ╚═╝ ██║        ██████╔╝██████╔╝                     ║
    ║             ╚═╝     ╚═╝╚═╝     ╚═╝        ╚═════╝ ╚═════╝                      ║
    ║                                                                                ║
    ║         {Colors.YELLOW}SMITH-WATERMAN PARALLEL COMPUTING{Colors.CYAN}          ║
    ║          {Colors.GREEN}Architecture & Parallel Computing{Colors.CYAN}          ║
    ║                                                                                ║
    ║  {Colors.WHITE}Authors: MOKEDDEM & BOUSSAHLA | Institution: USTHB{Colors.CYAN} ║
    ║  {Colors.WHITE}Master 2 Bioinformatics       | ACP Project 25/26{Colors.CYAN}  ║
    ║                                                                                ║
    ╚════════════════════════════════════════════════════════════════════════════════╝
{Colors.END}
    """
    print(logo)


def print_separator(char="═", length=75):
    """Print a separator line."""
    print(f"{Colors.BLUE}{char * length}{Colors.END}")


def print_header(text):
    """Print a section header."""
    print()
    print_separator()
    print(f"{Colors.BOLD}{Colors.CYAN}{text.center(75)}{Colors.END}")
    print_separator()
    print()


def print_success(text):
    """Print success message."""
    print(f"{Colors.GREEN} {text}{Colors.END}")


def print_error(text):
    """Print error message."""
    print(f"{Colors.RED}  {text}{Colors.END}")


def print_info(text):
    """Print info message."""
    print(f"{Colors.YELLOW}ℹ {text}{Colors.END}")


def print_progress(current, total, text=""):
    """Print progress indicator."""
    percent = int((current / total) * 100)
    bar_length = 40
    filled = int(bar_length * current / total)
    bar = "█" * filled + "░" * (bar_length - filled)
    print(f"\r{Colors.CYAN}[{bar}] {percent}% {text}{Colors.END}", end="", flush=True)
    if current == total:
        print()


def get_input(prompt, default=None):
    """Get user input with optional default."""
    if default:
        prompt_text = f"{Colors.YELLOW}{prompt} [{default}]: {Colors.END}"
    else:
        prompt_text = f"{Colors.YELLOW}{prompt}: {Colors.END}"

    user_input = input(prompt_text).strip()
    return user_input if user_input else default


def wait_for_enter(message="Press ENTER to continue..."):
    """Wait for user to press enter."""
    input(f"\n{Colors.YELLOW}{message}{Colors.END}")


def show_system_info():
    """Display system information."""
    print_header("SYSTEM INFORMATION")
    num_cores = cpu_count()
    print(f"  CPU Cores Available: {Colors.GREEN}{num_cores}{Colors.END}")
    print(f"  Python Version: {Colors.GREEN}{sys.version.split()[0]}{Colors.END}")
    print(f"  Operating System: {Colors.GREEN}{os.name}{Colors.END}")
    print()


def run_sequential():
    """Run sequential Smith-Waterman."""
    clear_screen()
    print_logo()
    print_header("SEQUENTIAL SMITH-WATERMAN")

    # Get parameters
    size = int(get_input("Enter sequence length", "500"))

    print_info(f"Generating sequences of length {size}...")
    seq_a = generate_random_sequence(size)
    seq_b = generate_random_sequence(size)

    print_info("Running sequential Smith-Waterman...")
    start = time.perf_counter()
    score, matrix = smith_waterman_sequential(seq_a, seq_b)
    end = time.perf_counter()
    elapsed = end - start

    print()
    print_separator("─")
    print(f"  {Colors.BOLD}Results:{Colors.END}")
    print(f"    Sequence Length: {Colors.CYAN}{size} × {size}{Colors.END}")
    print(f"    Alignment Score: {Colors.CYAN}{score}{Colors.END}")
    print(f"    Execution Time:  {Colors.GREEN}{elapsed:.4f} seconds{Colors.END}")
    print(f"    Matrix Shape:    {Colors.CYAN}{matrix.shape}{Colors.END}")
    print_separator("─")

    print_success("Sequential execution completed!")
    wait_for_enter()


def run_profiling():
    """Run profiling analysis."""
    clear_screen()
    print_logo()
    print_header("PERFORMANCE PROFILING")

    size = int(get_input("Enter sequence length", "500"))

    print()
    print_info(f"Profiling Smith-Waterman for {size}×{size} sequences...")
    print_info("This will show where execution time is spent...")
    print()

    wait_for_enter("Press ENTER to start profiling...")

    # Run profiling
    profiler.profile_smith_waterman(size)

    wait_for_enter()


def run_parallel():
    """Run parallel Smith-Waterman."""
    clear_screen()
    print_logo()
    print_header("PARALLEL SMITH-WATERMAN (WAVEFRONT)")

    num_cores = cpu_count()
    print_info(f"System has {num_cores} CPU cores available")
    print()

    # Get parameters
    size = int(get_input("Enter sequence length", "500"))
    num_proc = int(get_input(f"Enter number of processes (1-{num_cores})", "4"))

    if num_proc > num_cores:
        print_error(
            f"Warning: Using {num_proc} processes on {num_cores} cores (may cause overhead)"
        )

    print()
    print_info(f"Generating sequences of length {size}...")
    seq_a = generate_random_sequence(size)
    seq_b = generate_random_sequence(size)

    print_info(f"Running parallel Smith-Waterman with {num_proc} processes...")
    print_info("Using wavefront (anti-diagonal) parallelism...")

    start = time.perf_counter()
    score, matrix = smith_waterman_parallel(seq_a, seq_b, num_proc)
    end = time.perf_counter()
    elapsed = end - start

    # Also run sequential for comparison
    print_info("Running sequential version for comparison...")
    start_seq = time.perf_counter()
    score_seq, _ = smith_waterman_sequential(seq_a, seq_b)
    end_seq = time.perf_counter()
    elapsed_seq = end_seq - start_seq

    speedup = elapsed_seq / elapsed
    efficiency = (speedup / num_proc) * 100

    print()
    print_separator("─")
    print(f"  {Colors.BOLD}Results:{Colors.END}")
    print(f"    Sequence Length:    {Colors.CYAN}{size} × {size}{Colors.END}")
    print(f"    Number of Processes: {Colors.CYAN}{num_proc}{Colors.END}")
    print()
    print(f"    Sequential Time:    {Colors.YELLOW}{elapsed_seq:.4f}s{Colors.END}")
    print(f"    Parallel Time:      {Colors.GREEN}{elapsed:.4f}s{Colors.END}")
    print(f"    Speedup:            {Colors.GREEN}{speedup:.2f}×{Colors.END}")
    print(f"    Efficiency:         {Colors.GREEN}{efficiency:.1f}%{Colors.END}")
    print()
    print(f"    Alignment Score:    {Colors.CYAN}{score}{Colors.END}")
    print(
        f"    Scores Match:       {Colors.GREEN if score == score_seq else Colors.RED}{'Yes ✓' if score == score_seq else 'No  '}{Colors.END}"
    )
    print_separator("─")

    print_success("Parallel execution completed!")
    wait_for_enter()


def run_benchmark():
    """Run comprehensive benchmark suite."""
    clear_screen()
    print_logo()
    print_header("COMPREHENSIVE BENCHMARK SUITE")

    num_cores = cpu_count()
    print_info(f"System has {num_cores} CPU cores available")
    print()

    # Get configuration
    print(f"{Colors.BOLD}Benchmark Configuration:{Colors.END}")
    print()

    # Sizes
    sizes_input = get_input("Enter sizes to test (comma-separated)", "500,1000")
    sizes = [int(s.strip()) for s in sizes_input.split(",")]

    # Process counts
    proc_input = get_input("Enter process counts (comma-separated)", "1,2,4,8")
    process_counts = [int(p.strip()) for p in proc_input.split(",")]

    repeats = int(get_input("Number of repetitions per test", "3"))

    print()
    print_separator("─")
    print(f"  Sizes: {Colors.CYAN}{sizes}{Colors.END}")
    print(f"  Process counts: {Colors.CYAN}{process_counts}{Colors.END}")
    print(f"  Repeats: {Colors.CYAN}{repeats}{Colors.END}")
    print(
        f"  Total tests: {Colors.CYAN}{len(sizes) * (1 + len(process_counts))}{Colors.END}"
    )
    print_separator("─")

    print()
    wait_for_enter(
        "Press ENTER to start benchmarking (this will take several minutes)..."
    )
    print()

    # Run benchmark
    results = benchmark_module.run_full_benchmark(sizes, process_counts, repeats)

    # Save results
    csv_path = os.path.join("results", "benchmark_results.csv")
    benchmark_module.save_results_csv(results, csv_path)

    # Print summary
    benchmark_module.print_summary_table(results)

    print()
    print_success(f"Results saved to: {csv_path}")

    # Ask about plotting
    print()
    plot_now = get_input("Generate plots now? (y/n)", "y").lower()

    if plot_now == "y":
        print()
        print_info("Generating performance plots...")
        try:
            plotter.plot_performance(results)
            print_success("Plots generated successfully!")
            print_info("Saved to: results/performance_analysis.png")
        except Exception as e:
            print_error(f"Error generating plots: {e}")

    wait_for_enter()


def run_correctness_test():
    """Run correctness verification."""
    clear_screen()
    print_logo()
    print_header("CORRECTNESS VERIFICATION")

    print_info("Testing parallel implementation against sequential baseline...")
    print()

    test_sizes = [50, 100, 200]
    process_counts = [2, 4, 8]

    all_passed = True

    for size in test_sizes:
        print(f"\n{Colors.BOLD}Testing {size}×{size}:{Colors.END}")

        seq_a = generate_random_sequence(size, seed=size)
        seq_b = generate_random_sequence(size, seed=size + 1)

        score_seq, matrix_seq = smith_waterman_sequential(seq_a, seq_b)

        for num_proc in process_counts:
            score_par, matrix_par = smith_waterman_parallel(seq_a, seq_b, num_proc)

            matrices_match = (matrix_seq == matrix_par).all()
            scores_match = score_seq == score_par

            if matrices_match and scores_match:
                print(f"  {num_proc} processes: {Colors.GREEN}PASS ✓{Colors.END}")
            else:
                print(f"  {num_proc} processes: {Colors.RED}FAIL  {Colors.END}")
                all_passed = False

    print()
    print_separator("─")
    if all_passed:
        print_success("All correctness tests PASSED! ✓")
        print_info("Parallel implementation matches sequential exactly.")
    else:
        print_error("Some tests FAILED!")
        print_info("Check implementation for bugs.")
    print_separator("─")

    wait_for_enter()


def show_main_menu():
    """Display main menu and get user choice."""
    clear_screen()
    print_logo()
    show_system_info()

    print_header("MAIN MENU")

    menu_options = [
        ("1", "Run Sequential Smith-Waterman", "Execute baseline implementation"),
        ("2", "Run Parallel Smith-Waterman", "Execute wavefront parallelization"),
        ("3", "Performance Profiling", "Identify computational bottlenecks"),
        ("4", "Comprehensive Benchmark", "Full performance evaluation"),
        ("5", "Correctness Verification", "Validate parallel vs sequential"),
        ("6", "Generate Plots Only", "Visualize existing benchmark data"),
        ("7", "About This Project", "Information and credits"),
        ("0", "Exit", "Quit application"),
    ]

    for num, title, desc in menu_options:
        print(
            f"  {Colors.BOLD}{Colors.CYAN}[{num}]{Colors.END} {Colors.BOLD}{title}{Colors.END}"
        )
        print(f"      {Colors.YELLOW}{desc}{Colors.END}")
        print()

    print_separator("─")
    choice = get_input("Select option", "0")

    return choice


def show_about():
    """Show project information."""
    clear_screen()
    print_logo()
    print_header("ABOUT THIS PROJECT")

    about_text = f"""
    {Colors.BOLD}Project:{Colors.END} Parallel Smith-Waterman Algorithm
    {Colors.BOLD}Course:{Colors.END} Architecture & Parallel Computing (ACP)
    {Colors.BOLD}Level:{Colors.END} Master 2 Bioinformatics
    {Colors.BOLD}Institution:{Colors.END} USTHB (University of Science and Technology Houari Boumediene)
    
    {Colors.BOLD}Authors:{Colors.END}
      • MOKEDDEM (MM)
      • BOUSSAHLA (BB)
    
    {Colors.BOLD}Objectives:{Colors.END}
      • Implement parallel Smith-Waterman algorithm
      • Demonstrate wavefront (anti-diagonal) parallelism
      • Analyze performance using Amdahl's and Gustafson's laws
      • Achieve measurable speedup on multi-core CPU
    
    {Colors.BOLD}Key Achievements:{Colors.END}
       3.27× speedup with 4 processes (500×500)
       98.6% parallel efficiency (2 processes)
       Amdahl's Law validated (~7.5% serial fraction)
       Correctness verified (parallel matches sequential)
    
    {Colors.BOLD}Technologies:{Colors.END}
      • Python 3.9+ with multiprocessing
      • NumPy for matrix operations
      • Matplotlib for visualization
      • Shared-memory parallel architecture
    
    {Colors.BOLD}Algorithm:{Colors.END} Smith-Waterman (local sequence alignment)
    {Colors.BOLD}Parallelization:{Colors.END} Wavefront / Anti-diagonal pattern
    {Colors.BOLD}Synchronization:{Colors.END} Barrier-based coordination
    
    {Colors.CYAN}For more information, see the project README.md{Colors.END}
    """

    print(about_text)
    wait_for_enter()


def generate_plots_only():
    """Generate plots from existing benchmark data."""
    clear_screen()
    print_logo()
    print_header("GENERATE PERFORMANCE PLOTS")

    csv_path = os.path.join("results", "benchmark_results.csv")

    if not os.path.exists(csv_path):
        print_error(f"Benchmark data not found: {csv_path}")
        print_info("Please run benchmark suite first (Option 4)")
        wait_for_enter()
        return

    print_info(f"Loading data from: {csv_path}")

    try:
        results = plotter.load_results(csv_path)
        print_success(f"Loaded {len(results)} benchmark results")
        print()

        print_info("Generating performance plots...")
        plotter.plot_performance(results)

        print_success("Plots generated successfully!")
        print_info("Saved to: results/performance_analysis.png")

        print()
        plotter.print_analysis_summary(results)

    except Exception as e:
        print_error(f"Error: {e}")

    wait_for_enter()


def main():
    """Main application loop."""
    while True:
        try:
            choice = show_main_menu()

            if choice == "1":
                run_sequential()
            elif choice == "2":
                run_parallel()
            elif choice == "3":
                run_profiling()
            elif choice == "4":
                run_benchmark()
            elif choice == "5":
                run_correctness_test()
            elif choice == "6":
                generate_plots_only()
            elif choice == "7":
                show_about()
            elif choice == "0":
                clear_screen()
                print()
                print_separator()
                print(
                    f"{Colors.CYAN}{Colors.BOLD}{'Thank you for using SW-ACP!'.center(75)}{Colors.END}"
                )
                print(
                    f"{Colors.YELLOW}{'MOKEDDEM & BOUSSAHLA - USTHB'.center(75)}{Colors.END}"
                )
                print_separator()
                print()
                sys.exit(0)
            else:
                print_error("Invalid option. Please try again.")
                time.sleep(1)

        except KeyboardInterrupt:
            print()
            print_error("\nOperation cancelled by user.")
            wait_for_enter()
        except Exception as e:
            print_error(f"An error occurred: {e}")
            wait_for_enter()


if __name__ == "__main__":
    main()

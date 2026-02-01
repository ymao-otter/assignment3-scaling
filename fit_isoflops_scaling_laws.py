#!/usr/bin/env python3
"""
Script to fit scaling laws using the IsoFLOPs method.

This script:
1. Loads training run data from isoflops_curves.json
2. For each compute budget, finds the optimal model size (lowest loss)
3. Fits power law scaling laws for N_opt(C) and D_opt(C)
4. Extrapolates to 10^23 and 10^24 FLOPs
5. Creates plots showing the fitted scaling laws
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from collections import defaultdict


def load_data(filepath):
    """Load training run data from JSON file."""
    with open(filepath, "r") as f:
        data = json.load(f)
    return data


def find_optimal_runs(data):
    """
    For each compute budget, find the run with the lowest final loss.

    Returns:
        List of tuples (compute_budget, optimal_parameters, optimal_loss, optimal_dataset_size)
    """
    # Group runs by compute budget
    runs_by_budget = defaultdict(list)
    for run in data:
        budget = run["compute_budget"]
        runs_by_budget[budget].append(run)

    # Find optimal run for each budget
    optimal_runs = []
    for budget, runs in sorted(runs_by_budget.items()):
        # Find run with minimum loss
        optimal_run = min(runs, key=lambda x: x["final_loss"])

        # Calculate optimal dataset size: D = C / (6N)
        # For transformers, compute ≈ 6ND (forward + backward pass)
        N_opt = optimal_run["parameters"]
        D_opt = budget / (6 * N_opt)

        optimal_runs.append((budget, N_opt, optimal_run["final_loss"], D_opt))

    return optimal_runs


def power_law(x, a, b):
    """Power law function: y = a * x^b"""
    return a * np.power(x, b)


def fit_scaling_law(C_values, y_values, y_name="y"):
    """
    Fit a power law: y = a * C^b

    Args:
        C_values: Compute budgets
        y_values: Corresponding y values (N_opt or D_opt)
        y_name: Name for printing

    Returns:
        Tuple of (a, b, fitted_function)
    """
    # Fit in log-log space for better numerical stability
    log_C = np.log(C_values)
    log_y = np.log(y_values)

    # Linear fit: log(y) = log(a) + b * log(C)
    coeffs = np.polyfit(log_C, log_y, 1)
    b = coeffs[0]
    log_a = coeffs[1]
    a = np.exp(log_a)

    print(f"\n{y_name} scaling law: {y_name} = {a:.4e} * C^{b:.4f}")

    # Return the fitted function
    def fitted_func(C):
        return a * np.power(C, b)

    return a, b, fitted_func


def plot_scaling_laws(optimal_runs, N_opt_func, D_opt_func):
    """
    Create plots for both scaling laws.

    Args:
        optimal_runs: List of (C, N_opt, loss, D_opt) tuples
        N_opt_func: Fitted function for N_opt(C)
        D_opt_func: Fitted function for D_opt(C)
    """
    C_values = np.array([run[0] for run in optimal_runs])
    N_opt_values = np.array([run[1] for run in optimal_runs])
    D_opt_values = np.array([run[3] for run in optimal_runs])

    # Create extrapolation range up to 10^24 FLOPs
    C_min = C_values.min()
    C_max = 1e24
    C_extrapolate = np.logspace(np.log10(C_min), np.log10(C_max), 100)

    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Model Size Scaling Law
    ax1.loglog(
        C_values, N_opt_values, "o", markersize=8, label="Optimal runs", color="blue"
    )
    ax1.loglog(
        C_extrapolate,
        N_opt_func(C_extrapolate),
        "-",
        linewidth=2,
        label="Fitted scaling law",
        color="red",
    )
    ax1.axvline(1e23, color="green", linestyle="--", alpha=0.7, label="10²³ FLOPs")
    ax1.axvline(1e24, color="purple", linestyle="--", alpha=0.7, label="10²⁴ FLOPs")
    ax1.set_xlabel("Compute Budget (FLOPs)", fontsize=12)
    ax1.set_ylabel("Optimal Model Size (parameters)", fontsize=12)
    ax1.set_title("Scaling Law for Model Size", fontsize=14, fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=10)

    # Plot 2: Dataset Size Scaling Law
    ax2.loglog(
        C_values, D_opt_values, "o", markersize=8, label="Optimal runs", color="blue"
    )
    ax2.loglog(
        C_extrapolate,
        D_opt_func(C_extrapolate),
        "-",
        linewidth=2,
        label="Fitted scaling law",
        color="red",
    )
    ax2.axvline(1e23, color="green", linestyle="--", alpha=0.7, label="10²³ FLOPs")
    ax2.axvline(1e24, color="purple", linestyle="--", alpha=0.7, label="10²⁴ FLOPs")
    ax2.set_xlabel("Compute Budget (FLOPs)", fontsize=12)
    ax2.set_ylabel("Optimal Dataset Size (tokens)", fontsize=12)
    ax2.set_title("Scaling Law for Dataset Size", fontsize=14, fontweight="bold")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig("isoflops_scaling_laws.png", dpi=300, bbox_inches="tight")
    print("\nPlot saved as 'isoflops_scaling_laws.png'")
    plt.show()


def main():
    """Main function to run the IsoFLOPs scaling law analysis."""
    print("=" * 70)
    print("IsoFLOPs Scaling Law Analysis")
    print("=" * 70)

    # Load data
    data_path = "data/isoflops_curves.json"
    print(f"\nLoading data from {data_path}...")
    data = load_data(data_path)
    print(f"Loaded {len(data)} training runs")

    # Find optimal runs for each compute budget
    print("\nFinding optimal runs for each compute budget...")
    optimal_runs = find_optimal_runs(data)

    print(f"\nFound {len(optimal_runs)} distinct compute budgets:")
    print(
        "\nCompute Budget (FLOPs) | Optimal Model Size | Final Loss | Optimal Dataset Size"
    )
    print("-" * 85)
    for C, N_opt, loss, D_opt in optimal_runs:
        print(f"{C:22.2e} | {N_opt:18,} | {loss:10.6f} | {D_opt:20.2e}")

    # Extract data for fitting
    C_values = np.array([run[0] for run in optimal_runs])
    N_opt_values = np.array([run[1] for run in optimal_runs])
    D_opt_values = np.array([run[3] for run in optimal_runs])

    # Fit scaling laws
    print("\n" + "=" * 70)
    print("Fitting Scaling Laws")
    print("=" * 70)

    a_N, b_N, N_opt_func = fit_scaling_law(C_values, N_opt_values, "N_opt")
    a_D, b_D, D_opt_func = fit_scaling_law(C_values, D_opt_values, "D_opt")

    # Make predictions for 10^23 and 10^24 FLOPs
    print("\n" + "=" * 70)
    print("Predictions for Large Compute Budgets")
    print("=" * 70)

    C_pred = [1e23, 1e24]
    for C in C_pred:
        N_pred = N_opt_func(C)
        D_pred = D_opt_func(C)
        print(f"\nFor compute budget of {C:.0e} FLOPs:")
        print(f"  Optimal model size:   {N_pred:,.0f} parameters ({N_pred:.3e})")
        print(f"  Optimal dataset size: {D_pred:,.0f} tokens ({D_pred:.3e})")

    # Create plots
    print("\n" + "=" * 70)
    print("Creating Plots")
    print("=" * 70)
    plot_scaling_laws(optimal_runs, N_opt_func, D_opt_func)

    print("\n" + "=" * 70)
    print("Analysis Complete!")
    print("=" * 70)

    # Print one-sentence summaries
    print("\n" + "=" * 70)
    print("DELIVERABLE RESPONSES")
    print("=" * 70)
    print("\n1. Model Size Prediction:")
    N_23 = N_opt_func(1e23)
    N_24 = N_opt_func(1e24)
    print(
        f"   For a compute budget of 10²³ FLOPs, the predicted optimal model size is "
        f"{N_23:,.0f} parameters, and for 10²⁴ FLOPs, it is {N_24:,.0f} parameters."
    )

    print("\n2. Dataset Size Prediction:")
    D_23 = D_opt_func(1e23)
    D_24 = D_opt_func(1e24)
    print(
        f"   For a compute budget of 10²³ FLOPs, the predicted optimal dataset size is "
        f"{D_23:,.0f} tokens, and for 10²⁴ FLOPs, it is {D_24:,.0f} tokens."
    )
    print()


if __name__ == "__main__":
    main()

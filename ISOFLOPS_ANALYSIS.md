# IsoFLOPs Scaling Law Analysis

## Overview

This analysis implements the IsoFLOPs method for fitting scaling laws using the final training loss from a set of training runs. The method:

1. Groups training runs by compute budget
2. For each compute budget, identifies the optimal model size (lowest final loss)
3. Fits power law scaling laws for both model size and dataset size
4. Extrapolates to large compute budgets (10²³ and 10²⁴ FLOPs)

## Methodology

### Data Processing

From the `data/isoflops_curves.json` file, we identified 9 distinct compute budgets with the following optimal configurations:

| Compute Budget (FLOPs) | Optimal Model Size (params) | Final Loss | Optimal Dataset Size (tokens) |
|-------------------------|----------------------------|------------|------------------------------|
| 6.00e+18               | 762,093,419                | 5.900      | 1.31e+09                    |
| 1.00e+19               | 806,647,749                | 5.618      | 2.07e+09                    |
| 3.00e+19               | 1,536,852,354              | 5.107      | 3.25e+09                    |
| 6.00e+19               | 1,952,041,776              | 4.831      | 5.12e+09                    |
| 1.00e+20               | 3,253,402,960              | 4.653      | 5.12e+09                    |
| 3.00e+20               | 5,903,836,027              | 4.311      | 8.47e+09                    |
| 6.00e+20               | 6,971,055,968              | 4.121      | 1.43e+10                    |
| 1.00e+21               | 6,859,328,563              | 4.003      | 2.43e+10                    |
| 3.00e+21               | 12,148,905,329             | 3.773      | 4.12e+10                    |

### Scaling Laws Fitted

Using power law fitting in log-log space, we obtained:

**Model Size Scaling Law:**
```
N_opt(C) = 1.1634 * C^0.4687
```

**Dataset Size Scaling Law:**
```
D_opt(C) = 0.1433 * C^0.5313
```

Note: The exponents sum to approximately 1.0 (0.4687 + 0.5313 = 1.0), which is consistent with the relationship C ≈ 6ND for transformer training.

## Deliverable 1: Model Size Scaling Law

### Plot

See `isoflops_scaling_laws.png` (left panel) showing:
- Blue dots: Optimal model sizes from training runs
- Red line: Fitted scaling law N_opt(C) = 1.1634 * C^0.4687
- Green dashed line: Extrapolation to 10²³ FLOPs
- Purple dashed line: Extrapolation to 10²⁴ FLOPs

### Predictions

**For a compute budget of 10²³ FLOPs, the predicted optimal model size is 70,054,233,905 parameters (≈70B), and for 10²⁴ FLOPs, it is 206,118,539,185 parameters (≈206B).**

## Deliverable 2: Dataset Size Scaling Law

### Plot

See `isoflops_scaling_laws.png` (right panel) showing:
- Blue dots: Optimal dataset sizes computed from training runs
- Red line: Fitted scaling law D_opt(C) = 0.1433 * C^0.5313
- Green dashed line: Extrapolation to 10²³ FLOPs
- Purple dashed line: Extrapolation to 10²⁴ FLOPs

### Predictions

**For a compute budget of 10²³ FLOPs, the predicted optimal dataset size is 237,910,911,842 tokens (≈238B), and for 10²⁴ FLOPs, it is 808,596,195,789 tokens (≈809B).**

## Implementation Details

The analysis was performed using:
- **Language:** Python 3.12
- **Key Libraries:** NumPy, SciPy, Matplotlib
- **Fitting Method:** Linear regression in log-log space for numerical stability
- **Dataset Size Calculation:** D_opt = C / (6 * N_opt), based on the transformer compute formula C ≈ 6ND

## Files Generated

1. `fit_isoflops_scaling_laws.py` - Main analysis script
2. `isoflops_scaling_laws.png` - Visualization of both scaling laws
3. `ISOFLOPS_ANALYSIS.md` - This summary document

## Interpretation

The fitted scaling laws suggest:
- Model size should scale approximately as C^0.47 (slightly sub-linear with square root)
- Dataset size should scale approximately as C^0.53 (slightly super-linear with square root)
- As compute budgets increase, the optimal allocation shifts slightly toward more data relative to parameters
- For very large compute budgets (10²³-10²⁴ FLOPs), we should train models in the 70B-206B parameter range on 238B-809B tokens

# IsoFLOPs Scaling Law Analysis - Usage Guide

## Quick Start

To reproduce the IsoFLOPs scaling law analysis:

```bash
cd /Users/yimao/cs336/assignment3-scaling
uv run python fit_isoflops_scaling_laws.py
```

## What This Does

The script will:
1. Load training run data from `data/isoflops_curves.json`
2. Identify optimal model sizes for each compute budget
3. Fit power law scaling laws for both model size and dataset size
4. Generate predictions for 10²³ and 10²⁴ FLOPs
5. Create a visualization saved as `isoflops_scaling_laws.png`

## Output

### Console Output
- Table of optimal runs for each compute budget
- Fitted scaling law equations
- Predictions for large compute budgets

### Generated Files
- `isoflops_scaling_laws.png` - Dual-panel plot showing both scaling laws

## Dependencies

The required dependencies are automatically managed by `uv`:
- numpy
- scipy
- matplotlib

They were added via:
```bash
uv add numpy scipy matplotlib
```

## Results Summary

**Model Size Predictions:**
- 10²³ FLOPs: ~70B parameters
- 10²⁴ FLOPs: ~206B parameters

**Dataset Size Predictions:**
- 10²³ FLOPs: ~238B tokens
- 10²⁴ FLOPs: ~809B tokens

**Scaling Laws:**
- N_opt(C) = 1.1634 * C^0.4687
- D_opt(C) = 0.1433 * C^0.5313

See `ISOFLOPS_ANALYSIS.md` for detailed analysis and interpretation.

#!/bin/bash
# Comparison script for testing different precision levels with PINNMamba

echo "======================================================================"
echo "PINNMamba Precision Comparison"
echo "======================================================================"
echo ""
echo "This script runs PINNMamba with different precision levels to compare:"
echo "  - Training stability"
echo "  - Final loss values"
echo "  - Relative L1/L2 errors"
echo "  - Runtime performance"
echo ""
echo "Results will be saved to logs/precision_comparison_*.log"
echo "======================================================================"
echo ""

# Create logs directory
mkdir -p logs

# Set default values
MODEL=${1:-PINNMamba}
DEVICE=${2:-cuda:0}
PDE=${3:-reaction}

echo "Configuration:"
echo "  Model: $MODEL"
echo "  Device: $DEVICE"
echo "  PDE: $PDE"
echo ""

# Run with float32 (baseline)
echo "======================================================================"
echo "1. Running with float32 (baseline)"
echo "======================================================================"
START_TIME=$(date +%s)
python ${PDE}_pinnmamba.py --model $MODEL --device $DEVICE --precision float32 2>&1 | tee logs/precision_comparison_float32.log
END_TIME=$(date +%s)
RUNTIME_FLOAT32=$((END_TIME - START_TIME))
echo "float32 runtime: ${RUNTIME_FLOAT32}s"
echo ""

# Run with float64
echo "======================================================================"
echo "2. Running with float64"
echo "======================================================================"
START_TIME=$(date +%s)
python ${PDE}_pinnmamba.py --model $MODEL --device $DEVICE --precision float64 2>&1 | tee logs/precision_comparison_float64.log
END_TIME=$(date +%s)
RUNTIME_FLOAT64=$((END_TIME - START_TIME))
echo "float64 runtime: ${RUNTIME_FLOAT64}s"
echo ""

# Run with FP128 (2x precision)
echo "======================================================================"
echo "3. Running with FP128 (2x float64 precision)"
echo "======================================================================"
START_TIME=$(date +%s)
python ${PDE}_pinnmamba.py --model $MODEL --device $DEVICE --precision fp128 2>&1 | tee logs/precision_comparison_fp128.log
END_TIME=$(date +%s)
RUNTIME_FP128=$((END_TIME - START_TIME))
echo "FP128 runtime: ${RUNTIME_FP128}s"
echo ""

# Run with FP256 (4x precision) - optional, commented by default due to slowdown
# echo "======================================================================"
# echo "4. Running with FP256 (4x float64 precision)"
# echo "======================================================================"
# START_TIME=$(date +%s)
# python ${PDE}_pinnmamba.py --model $MODEL --device $DEVICE --precision fp256 2>&1 | tee logs/precision_comparison_fp256.log
# END_TIME=$(date +%s)
# RUNTIME_FP256=$((END_TIME - START_TIME))
# echo "FP256 runtime: ${RUNTIME_FP256}s"
# echo ""

# Generate summary
echo ""
echo "======================================================================"
echo "COMPARISON SUMMARY"
echo "======================================================================"
echo ""
echo "Runtime Comparison:"
echo "  float32:  ${RUNTIME_FLOAT32}s (baseline)"
echo "  float64:  ${RUNTIME_FLOAT64}s ($(awk "BEGIN {printf \"%.2f\", $RUNTIME_FLOAT64/$RUNTIME_FLOAT32}")x)"
echo "  FP128:    ${RUNTIME_FP128}s ($(awk "BEGIN {printf \"%.2f\", $RUNTIME_FP128/$RUNTIME_FLOAT32}")x)"
echo ""

echo "Extracting final metrics..."
echo ""
echo "Final Losses:"
echo "  float32: $(grep "Train Loss:" logs/precision_comparison_float32.log | tail -1 | awk '{print $3}')"
echo "  float64: $(grep "Train Loss:" logs/precision_comparison_float64.log | tail -1 | awk '{print $3}')"
echo "  FP128:   $(grep "Train Loss:" logs/precision_comparison_fp128.log | tail -1 | awk '{print $3}')"
echo ""

echo "Relative L1 Errors:"
echo "  float32: $(grep "relative L1 error:" logs/precision_comparison_float32.log | awk '{print $4}')"
echo "  float64: $(grep "relative L1 error:" logs/precision_comparison_float64.log | awk '{print $4}')"
echo "  FP128:   $(grep "relative L1 error:" logs/precision_comparison_fp128.log | awk '{print $4}')"
echo ""

echo "Relative L2 Errors:"
echo "  float32: $(grep "relative L2 error:" logs/precision_comparison_float32.log | awk '{print $4}')"
echo "  float64: $(grep "relative L2 error:" logs/precision_comparison_float64.log | awk '{print $4}')"
echo "  FP128:   $(grep "relative L2 error:" logs/precision_comparison_fp128.log | awk '{print $4}')"
echo ""

echo "======================================================================"
echo "Detailed logs saved to:"
echo "  logs/precision_comparison_float32.log"
echo "  logs/precision_comparison_float64.log"
echo "  logs/precision_comparison_fp128.log"
echo "======================================================================"
echo ""
echo "Recommendation:"
echo "  - If FP128 shows lower errors with acceptable slowdown: use FP128"
echo "  - If float64 is sufficient: stick with float64"
echo "  - For production with stability issues: FP128 recommended"
echo ""

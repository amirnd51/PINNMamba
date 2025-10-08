

# PINNMamba

The official repo for PINNMamba. We highlight the advantages of using the State-Space Model in solving the physics partial differential equations.

[News]: The PINNMamba paper is accepted by ICML 2025.

## Get Started

### Basic Usage (Float32/Float64)

```shell
python reaction_pinnmamba.py --model PINNMamba --device 'cuda:0'
python wave_pinnmamba.py --model PINNMamba --device 'cuda:0'
python convection_pinnmamba.py --model PINNMamba --device 'cuda:0'
```

### Enhanced Numerical Stability with Extended Precision

This implementation now supports extended precision (FP128, FP256, FP512) for improved numerical stability and accuracy in PDE solving.

#### Quick Start with FP128 (Recommended)

```shell
# Install custom_dtypes package first
cd ../..
pip install -e .
cd examples/PINNMamba

# Run with FP128 (2× float64 precision)
python reaction_pinnmamba.py --model PINNMamba --device 'cuda:0' --precision fp128
python wave_pinnmamba.py --model PINNMamba --device 'cuda:0' --precision fp128
python convection_pinnmamba.py --model PINNMamba --device 'cuda:0' --precision fp128
```

#### Precision Options

| Precision | Mantissa Bits | Slowdown | Memory | Use Case |
|-----------|---------------|----------|--------|----------|
| `float32` | 24 | 1.0× | 1.0× | Baseline (default) |
| `float64` | 53 | ~1.0× | 2.0× | Standard double precision |
| `fp128` | 106 | ~3-4× | 4.0× | **Recommended** for stability |
| `fp256` | 212 | ~6-8× | 8.0× | High precision needs |
| `fp512` | 424 | ~15-25× | 16.0× | Extreme precision |

#### When to Use Extended Precision

Use FP128 or higher when:
- ✅ Training is unstable or diverges with float32/float64
- ✅ Loss values show NaN or Inf
- ✅ Gradients vanish or explode
- ✅ Need higher accuracy in PDE residuals
- ✅ Working with stiff PDEs or complex boundary conditions
- ✅ Computing higher-order derivatives (common in PINNs)

#### Comparison Across Precision Levels

Run automated comparison:

```shell
# Compare float32, float64, and fp128 for reaction PDE
bash compare_precision.sh PINNMamba cuda:0 reaction

# Compare for wave equation
bash compare_precision.sh PINNMamba cuda:0 wave

# Compare for convection equation
bash compare_precision.sh PINNMamba cuda:0 convection
```

Results will be saved to `logs/precision_comparison_*.log`

#### Performance Notes

**FP128 Benefits:**
- 2× the precision of float64 (106 bits vs 53 bits)
- Better gradient stability for PDE solving
- More accurate derivative computation
- Reduced numerical errors in loss calculation
- ~3-4× slowdown (often acceptable for improved convergence)

**Typical Improvements:**
- Lower final training loss
- Better relative L1/L2 errors
- More stable convergence curves
- Fewer training failures

#### Examples

```shell
# Standard float32 (fast but may be unstable)
python reaction_pinnmamba.py --model PINNMamba --device 'cuda:0' --precision float32

# Float64 (baseline precision)
python reaction_pinnmamba.py --model PINNMamba --device 'cuda:0' --precision float64

# FP128 (2× float64, recommended for stability)
python reaction_pinnmamba.py --model PINNMamba --device 'cuda:0' --precision fp128

# FP256 (4× float64, for very demanding cases)
python reaction_pinnmamba.py --model PINNMamba --device 'cuda:0' --precision fp256
```

#### Implementation Details

The extended precision support:
- Uses the `custom_dtypes` framework (located in `../../`)
- Provides full PyTorch autograd support
- Works transparently with existing PINNMamba models
- Automatically handles precision conversions
- No changes needed to model architecture

For more details on the custom precision framework, see `../../docs/PINNMAMBA_QUICKSTART.md`

#### Troubleshooting

**Import Error: "No module named 'custom_dtypes'"**
```shell
cd ../..
pip install -e .
```

**Out of Memory**
- Reduce batch size
- Use FP128 instead of FP256+
- Use gradient checkpointing

**Still Unstable with FP128**
- Try FP256: `--precision fp256`
- Check PDE formulation and boundary conditions
- Adjust learning rate
- Verify initial conditions

## Acknowledgement

We appreciate the following GitHub repos a lot for their valuable code base:

https://github.com/AdityaLab/pinnsformer

https://github.com/thuml/RoPINN

```
@article{xu2025sub,
  title={Sub-Sequential Physics-Informed Learning with State Space Model},
  author={Xu, Chenhui and Liu, Dancheng and Hu, Yuting and Li, Jiajie and Qin, Ruiyang and Zheng, Qingxiao and Xiong, Jinjun},
  journal={in International Conference on Machine Learning},
  year={2025}
}
```

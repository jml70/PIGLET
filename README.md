
# PIGLET: Physics Informed Gaussian process regression for Learning and Estimation of Turbulence

PIGLET is a MATLAB framework for physics-informed Gaussian process regression specifically designed for the reconstruction of turbulent flow fields from particle tracking data.

<img src="PIGLET_Logo.png" alt="PIGLET Logo" width="500" />

## Key Features

- Data assimilation of velocity and acceleration data in incompressible flows with Navier-Stokes dynamics
- Physics-informed constraints to ensure consistency with governing PDEs and boundary conditions
- Specialised covariance models for different canonical turbulent flows
- Uncertainty quantification with generative models
- Scalable algorithms suitable for large particle tracking datasets

## Core Functionality

### Base Framework (@BaseGP)
The `@BaseGP` class provides the foundational Gaussian process implementation with core functionality for kernel computations, hyperparameter optimization, and prediction algorithms. 
This base class handles the fundamental statistical learning components required for all physics-informed models.

### Isotropic Turbulence (@IsotropicGP)
The `@IsotropicGP` class models the flow as statistically homogeneous, isotropic and incompressible. 
This model is best suited for homogeneous, isotropic turbulence and provides efficient algorithms to learn the longitudinal autocorrelation function and energy spectrum.
However, it can also be applied to flows with inhomogeneous or anisotropic turbulence.
Only exact Gaussian process regression is supported.

### Homogeneous Turbulence (@HomogeneousGP)

The `@HomogeneousGP` class models the flow as statistically homogeneous and incompressible.
This model is a best suited for homogeneous turbulent flows, but also works well in inhomogeneous turbulent flows.
It provides a good, all-round option, balancing model complexity against fidelity.
It supports regression using scalable Bayesian inference methods and the incorporation of Navier-Stokes dynamics.

### Turbulent Channel Flow (@ChannelGP)
The `@ChannelGP` class is tailored for turbulent flows which are statistically homogeneous in two directions, such as turbulent channel flow.
It is possible to incorporate no-slip boundary conditions directly in the model. 
This specialization enables accurate modeling of near-wall effects.
It supports regression using scalable Bayesian inference methods.

### Incompressible Flow (@IncompressibleGP)
The `@IncompressibleGP` class extends the base functionality to enforce incompressible flow constraints, ensuring that predicted velocity fields satisfy the continuity equation. 
No statistical symmetries are applied.
This provides the most flexible Gaussian process model at the expense of model complexity, resulting in significantly higher training and inference costs.
Currently, only exact Gaussian process regression is supported.

## Dependencies

PIGLET requires [finufft](https://finufft.readthedocs.io/en/latest/). 
You can download one of the binary releases [from their github (easy)](https://github.com/flatironinstitute/finufft/releases) or [follow their instructions to build from source (hard)](https://finufft.readthedocs.io/en/latest/install.html).

If you want to use the DaViS Shake-The-Box import functionality, you will also need to install the `lvpyio` package in your MATLAB Python environment.
Follow the instructions in `examples/prism/README.md` to set up your MATLAB Python environment and install `lvpyio`.

## Installation

To install PIGLET:

1. Navigate to the PIGLET root directory
2. Edit `makepath.m` and provide paths to your local installation of finufft
3. Run `makepath` to add PIGLET to your MATLAB path
4. Download and extract data for the examples from [huggingface](https://huggingface.co/datasets/jml70/PIGLET-TestCases)
 
## Running Examples

Test cases and example scripts are located in the `examples` folder:

The examples demonstrate various use cases including:
- Square prism test case using experimental data imported from DaViS
- Channel flow test case using synthetic data from Lawson (2026)
- Isotropic turbulence test case using synthetic data from Lawson (2026)
- Turbulent duct flow test case from the 2nd Data Assimilation Challenge
- Incompressible flow prediction 

Each example folder contains a `README' with detailed comments explaining the setup, execution, and interpretation of results.

## Requirements

- MATLAB R2025b or later
- Statistics and Machine Learning Toolbox
- C++ compiler for MEX file compilation

## Acknowledgement

If you use PIGLET, please consider citing our work.

```
Lawson, J.M., 2026. Physics-informed Gaussian process regression for particle-tracking data assimilation. Physical Review Fluids, 11(1), p.014902.

@article{lawson2026physics,
  title={Physics-informed Gaussian process regression for particle-tracking data assimilation},
  author={Lawson, John M},
  journal={Physical Review Fluids},
  volume={11},
  number={1},
  pages={014902},
  year={2026},
  publisher={APS}
}
```

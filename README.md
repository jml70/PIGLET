
# PIGLET: Physics Informed Gaussian process regression for Learning and Estimation of Turbulence

PIGLET is a MATLAB framework for physics-informed Gaussian process regression specifically designed for the reconstruction of turbulent flow fields from particle tracking data. 

## Key Features

- Physics-informed constraints to ensure consistency with governing PDEs and boundary conditions
- Specialised covariance models for different turbulence configurations
- Uncertainty quantification with generative models
- Scalable algorithms suitable for large particle tracking datasets

## Core Functionality

### Base Framework (@BaseGP)
The `@BaseGP` class provides the foundational Gaussian process implementation with core functionality for kernel computations, hyperparameter optimization, and prediction algorithms. 
This base class handles the fundamental statistical learning components required for all physics-informed models.

### Incompressible Flow Modeling (@IncompressibleGP)
The `@IncompressibleGP` class extends the base functionality to enforce incompressible flow constraints, ensuring that predicted velocity fields satisfy the continuity equation. 
This physics-informed approach guarantees physically meaningful predictions for incompressible turbulent flows.

### Channel Flow Specialization (@ChannelGP)
The `@ChannelGP` class is tailored for channel flow configurations, incorporating boundary conditions and geometric constraints specific to wall-bounded turbulence. 
This specialization enables accurate modeling of near-wall effects and pressure gradient-driven flows commonly encountered in engineering applications.

### Isotropic Turbulence (@IsotropicGP)
The `@IsotropicGP` class handles isotropic turbulence scenarios where statistical properties are independent of spatial orientation. 
This implementation is optimized for homogeneous turbulent flows and provides efficient computation for scenarios with rotational symmetry.

## Installation

To install PIGLET, you need to compile the MEX files for optimal performance:

1. Navigate to the PIGLET root directory
2. Run `make'
3. Add PIGLET to your MATLAB path

## Running Examples

Test cases and example scripts are located in the `examples` folder:

The examples demonstrate various use cases including:
- Channel flow regression
- Isotropic turbulence modeling
- Incompressible flow prediction
- Hyperparameter optimization workflows

Each example folder contains a `README' with detailed comments explaining the setup, execution, and interpretation of results.

## Requirements

- MATLAB R2025b or later
- Statistics and Machine Learning Toolbox
- C++ compiler for MEX file compilation

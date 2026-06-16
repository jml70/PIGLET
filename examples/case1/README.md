# Data Assimilation Challenge Case #1: Turbulent Duct Flow

This folder provides scripts which can be used to reproduce the results of PIGLET's entry into the [2nd Data Assimilation Challenge](https://onera-flow-benchmarks.fr/en/Second_DA_1_Datasets).

There are seven steps to this process:
1. Import of the dataset into MATLAB format for
    - Two pulse case `case1_convert_2pulse.m`
    - Four pulse case `case1_import_4pulse.m`
    - Time resolved case `case1_import_tr.m`
2. Train a reduced order model of the mean flow field using `case1_train_mean_flow.m`
3. Train an `@IsotropicGP` model using `case1_train_isotropic.m` and `case1_fit_isotropic.m`
4. Convert to a `@HomogeneousGP` using `case1_hit_to_homogeneous.m`
5. Reconstruct flow fields and further train the model using `case1_reconstruct.m`
6. Evaluate and plot reconstructed flow fields using `case1_plot_reconstruction.m`
7. Export data from MATLAB to the challenge submission format using `case1_export.m`

# Description of the test case

The case simulates a synthetic experiment derived from a scaled direct numerical simulation of the incompressible turbulence in a square duct at a friction Reynolds number $Re_\tau \approx 1000$.
The flow is aligned with the $x_1$ direction with no-slip walls at $x_2 = 0$ and $2h$ and $x_3 = 0$ and $2h$, where $h = 0.1\text{m}$ is the half-height of the duct.
The bulk flow velocity $U_b$ is 0.2m/s.
The synthetic experiment provides the positions of tracers in a cubic box spanning $[0:h]\times [0:h] \times [0:h]$.
There are between $1000$ and $200,000$ tracers, corresponding to seeding concentrations between $0.001$ and $0.200$ ppp.
The highest seeding concentration represents a significant challenge for exact Gaussian process regression, since the kernel matrix alone would require $2.88\text{TB}$ of memory to store.
Therefore, solution using an the Bayesian inference method implemented in `@HomogenousGP` is essential.

# Importing the challenge datasets into MATLAB

The raw challenge particle files (`.dat` format) must be converted into MATLAB `.mat` files before use. 
There are three import scripts corresponding to the three measurement modalities:

- **`case1_import_2pulse.m`** - Imports two-pulse (TP) particle data. 
Loads pairs of particle images separated by a short time interval, computes mid-point positions and first-order velocity estimates using a 2-point finite-difference stencil, and saves one `.mat` file per timestep. 
A configurable fraction of particles (`f_crossval`) is held out for cross-validation.

- **`case1_import_4pulse.m`** - Imports four-pulse (FP) particle data. 
Matches particle tracks across four exposures and uses a higher-order polynomial stencil (`ppstencil`) to extract more accurate velocity and acceleration estimates. 
Both 2- and 4-point tracks are retained and saved together.

- **`case1_import_tr.m`** - Imports time-resolved (TR) Lagrangian particle tracking data. 
Assembles full particle trajectories across all available timesteps, filters short tracks, and applies a regularised spline smoothing filter to estimate position, velocity, and acceleration along each track. 
Outputs one `.mat` file per timestep.

A helper function **`case1_readdata.m`** is called internally by all three import scripts to parse a single raw `.dat` particle file, returning particle positions (in metres) and their integer IDs.

A helper function **`case1_loadmean.m`** loads the reference DNS mean velocity field from the `plotyz_Retau1000.dat` file (downloaded from the square-duct DNS database), parses the Reynolds stress tensor, and returns bulk flow statistics including $u_\tau$, $\delta_\nu$, $\varepsilon$, and $\eta$.

# Training the mean flow field

**`case1_train_mean_flow.m`** learns a reduced-order model of the mean velocity field directly from the sparse particle data across all available datasets and seeding densities. 
It assembles position/velocity pairs from every imported timestep and dataset, then fits a `SquareDuct` low-dimensional basis to the mean flow using regularised least squares. 
The fitted model and associated flow statistics are saved to `MeanFlow.mat` for use by subsequent scripts.

You should generate output that looks something like this:

<img width="800" alt="Mean flow field in a square duct learned by PIGLET" src="figures/case1_mean_flow.png" />
<img width="800" alt="Profiles of mean flow learned by PIGLET" src="figures/case1_mean_flow_profile.png" />

# Training an initial `@IsotropicGP` model

**`case1_train_isotropic.m`** builds a homogeneous isotropic Gaussian process (GP) model from the particle velocity data. 
It accumulates two-point velocity structure functions into radial histograms over many timesteps, then stores the result as an `IsotropicGP` object.
The model captures the turbulence energy spectrum, velocity variance, and measurement noise variance from the raw data.

**`case1_fit_isotropic.m`** fits parametric spectral models to the structure-function histograms produced by `case1_train_isotropic.m`. 
It solves a maximum-likelihood optimisation problem (using `fmincon` with a chosen algorithm, e.g. `sqp`, `active-set`) to determine the energy spectrum shape, turbulence intensity, and noise level. 
Acceleration noise variance is also estimated from the position-error budget. 
The fitted model is written back to the same file.

You should fit a model of the two-point correlation that looks something like this:
<img width="800" alt="Isotropic model of two-point correlation learned by PIGLET in a square duct flow" src="figures/case1_isotropic_correlation.png" />

# Convert to a `@HomogeneousGP` model

**`case1_hit_to_homogeneous.m`** converts the fitted isotropic GP into a `HomogeneousGP` model suitable for Gaussian Process Regression of very large datasets. 
The boundary condition on the duct walls at $y = 0$ and $z = 0$ is applied via the method of images.
This mirrors the velocity field antisymmetrically about the duct walls to enforce the no-slip boundary condition, then initialises the `HomogeneousGP` object from the isotropic energy spectrum using `fromIsotropicGP`.

You should generate something that looks a bit like a Battenburg cake:

<img width="800" alt="Antisymmetric model of the mean flow used by PIGLET to model square duct flow" src="figures/case1_mean_flow_antisymmetry.png" />

Note that the two-point correlation function here illustrates the antisymmetry condition.
Velocity fluctuations at $y=0$ are anticorrelated with those at $y=2h$.

<img width="800" alt="Antisymmetric model of the mean flow used by PIGLET to model square duct flow" src="figures/case1_correlation_antisymmetry.png" />


# Reconstruct flow fields and train using expectation-maximisation

**`case1_reconstruct.m`** is the main reconstruction script. It loads a `HomogeneousGP` model and performs GPR velocity field reconstruction on the 3D grid for each timestep. 
Three reconstruction algorithms are supported: `Exact` (full GP posterior), `PoE` (product-of-experts approximation), and `MAP` (maximum a posteriori with optional acceleration data). 
When `ensemble_training` is enabled, an ensemble of conditional realisations is drawn and added to the training set to iteratively refine the GP model via expectation-maximisation. Output files contain the reconstructed velocity field, velocity gradient tensor, pressure, and cross-validation residuals. 
The script is also compatible with SLURM array jobs for parallel cluster execution.

# Inspect reconstructed flow fields

**`case1_plot_reconstruction.m`** loads a single reconstruction file and produces a suite of diagnostic plots: 2-D slices of velocity components, vorticity, enstrophy, pressure, and (optionally) posterior uncertainty weights. 
It also performs cross-validation against the withheld particle subset and reports interpolation error statistics.

You should generate output that looks like this:

<img width="800" alt="Velocity field reconstructed for time resolved case at timestep 24 and seeding concentration of 0.050 ppp" src="figures/case1_TR_ppp_0_050_024.png" />

# Export to challenge submission format

**`case1_export.m`** converts the MATLAB reconstruction files into the HDF5 format required by the Data Assimilation Challenge submission portal. 
For each seeding density, it reads the reconstructed velocity, velocity gradient tensor, and pressure fields from the corresponding `.mat` file, normalises the pressure to the reference point, and writes all fields as linear arrays into an `.h5` file following the challenge naming convention. 
The helper function **`case1_generate_DA_output.m`** handles the actual HDF5 write calls and is called directly by `case1_export.m`.

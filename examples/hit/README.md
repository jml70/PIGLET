# Homogeneous Isotropic Turbulence

This dataset corresponds to a synthetic particle tracking experiment in isotropic turbulence.
A full description of the dataset and the methodology used are available at [https://doi.org/10.1103/zvm4-wtkq](https://doi.org/10.1103/zvm4-wtkq).

# Description of the test case

This case is derived from direct numerical simulation of turbulence in a $512^3$ periodic box of side length $2\pi$ at $R_\lambda \approx 122$.
Initially, the turbulence was externally forced to reach a statistically stationary state.
Then, the forcing was turned off and the trajectories of $2^{22}$ tracer particles were integrated using a fourth-order Adams-Bashforth method and cubic spline velocity interpolation for $1.0\tau_\eta$. 

The DNS data was was partitioned into $64$ sub-volumes of side-length $\pi/2$. 
Data was downsampled to 4096, 16384, or 65536 particles per sub-volume, corresponding to datasets `bigbox32x`, `bigbox8x` and `bigbox2x`.
Velocity data sampled on tracer trajectories are used to generate a synthetic four-pulse LPT measurement using a $2:1:2$ timing scheme with $\Delta t = 0.15\tau_\eta$ between the second and third pulses.
Over this timestep, the mean square displacement is $0.85\eta$ ($\approx 0.4\%$ of the domain). 
Additive white Gaussian noise was added to these trajectories to model position uncertainty, corresponding to a moderate measurement noise level $\sigma_u/u' = 0.01$ (the standard uncertainty in the particle position is $\sigma_x = 2.2324 \times 10^{-4}$).
Finally, a second order polynomial fit is applied to each trajectory to measure the (noisy) tracer position, velocity and acceleration.

# Train an initial `IsotropicGP` model

**`hit_train_isotropic.m`** builds a homogeneous isotropic Gaussian process model from the particle velocity data. 
It accumulates two-point velocity structure functions into radial histograms over many timesteps, then stores the result as an `IsotropicGP` object.

**`hit_fit_isotropic.m`** fits parametric spectral models to the structure-function histograms produced by `hit_train_isotropic.m`. 
The model captures the turbulence energy spectrum, velocity variance, and measurement noise variance from the raw data.
It solves a maximum-likelihood optimisation problem to determine the energy spectrum shape, turbulence intensity, and noise level. 
Acceleration noise variance is also estimated from the position-error budget. 
The fitted model is written back to the same file.

There is sufficient data in the `bigbox32x/noise1` dataset to fit a model of the two-point correlation.
Even though this dataset is very sparse and noisy (4096 particles in a $(214\eta)^3$ volume), the fitted model correctly recovers the energy dissipation rate ($\epsilon \approx 1.06\epsilon_{DNS}$) and the noise level ($\sigma_u = 0.0093u'$) from the raw data.

The two-point correlation function should look something like this:

<img width="800" alt="Isotropic model of two-point correlation learned by PIGLET in a synthetic isotropic turbulence experiment" src="figures/hit_isotropic_correlation.png" />

The corresopnding 3D energy spectrum should look something like this:

<img width="800" alt="Isotropic model of energy spectrum learned by PIGLET in a synthetic isotropic turbulence experiment" src="figures/hit_energy_spectrum.png" />

The velocity structure functions should look something like this:

<img width="800" alt="Isotropic model of two-point structure functions learned by PIGLET in a synthetic isotropic turbulence experiment" src="figures/hit_isotropic_structure_functions.png" />


# Convert to a `HomogeneousGP` model

**`hit_to_homogeneous.m`** converts the fitted isotropic GP into a `HomogeneousGP` model suitable for Gaussian Process Regression of very large datasets. 
This step makes an approximation: the initial `IsotropicGP` represents an infinite-dimensional Gaussian process, whereas `HomogeneousGP` approximates this process with a finite number of Fourier modes.
This implies a correlation function which is spatially periodic.
This enables inference of very large datasets, since the GPR problem can be formulated as an optimisation problem.
This is much faster and requires significantly less memory to solve than the exact GPR problem for large numbers of particles (over $\sim 50,000$).
It also enables inference using acceleration data.

# Reconstruct flow fields 

Run `hit_reconstruct.m` to infer Eulerian flow quantities from particle measurements using the homogeneous GP model. The script loads input particle clouds, defines a reconstruction grid, then calls `gpmodel.predict(...)` using a chosen algorithm (e.g. `MAP`, `Exact` or `PoE`).
For each sample, it writes an output MAT file (`s%04d.mat`) containing reconstructed fields and supporting metadata. 
Depending on options, reconstruction can include velocity predictions, uncertainty estimates, ensemble realisations, acceleration fields and pressure. 
The script supports batch execution with SLURM and uses MATLAB parallel toolbox to run across multiple cores on the same machine.

# Inspect reconstructed flow fields

**`hit_plot_reconstruction.m`** loads a single reconstruction file and produces a suite of diagnostic plots.
It also performs cross-validation against the ground truth and reports some error statistics.

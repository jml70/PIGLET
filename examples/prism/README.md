# Square Prism Wake Flow

This case shows an example of how experimental data acquired using DaViS Shake-The-Box (STB) can be processed using PIGLET.
A full description of the dataset and the methodology used are available at [https://doi.org/10.1103/zvm4-wtkq](https://doi.org/10.1103/zvm4-wtkq).

The main steps in velocity field reconstruction are:
1. **`prism_import.m`** - Imports STB particle tracks from DaViS format into PIGLET. Optionally, the tracks can be partitioned into training and testing sets for cross-validation. Note: this requires the `lvpyio` package to be installed in your MATLAB Python environment.
2. **`prism_initialise_homogeneous.m`** - Initialises a `HomogeneousGP` model with an initial mean flow and Gaussian-blob covariance.
3. **`prism_reconstruct.m`** - Reconstructs the velocity field using the initialised model. Optionally, the model can be updated with new data and the reconstruction repeated.
4. **`prism_update_homogeneous.m`** - Updates the `HomogeneousGP` model with new training data.
5. **`prism_plot_reconstruction.m`** - Plots the reconstructed velocity field. Some example plots are included in the `figures` folder.

# Set up your MATLAB Python environment

Check that your MATLAB Python environment is configured correctly. Run:
```matlab
pyenv
```

From the MATLAB command line. The output should show the path to your Python executable, and the version of Python being used. 

Make sure that the `lvpyio` package is installed in this environment. You can install it using pip:
```bash
pip install lvpyio
```

# Import Shake-The-Box tracks

Update `prism_import.m` with the correct paths to your Shake-The-Box data. 
This script will import tracks from DaViS into MATLAB-readable format.
Currently, only time-series data are supported.

Particle tracks are validated and filtered to remove short tracks and those that exceed specified bounds.
The fraction of tracks partitioned into training and cross-validation sets can be performed by setting the `f_cross` parameter.
Linear transformations can be optionally applied using `rotation` and `translation` parameters.
The range of time steps to be imported can be specified using the `tidx` parameter (a unity-based index from the start of the recording).
A smoothing spline filter is used to differentiate the particle tracks and compute velocities and accelerations.
The one-sided equivalent noise bandwidth of the smoothing spline filter can be specified using the `f_cutoff` parameter (in Hz).

Run `prism_import.m` to import the tracks into PIGLET. The tracks will be saved in a `.mat` file under the pattern specified by `dst_pat`.

# Initialise the Gaussian Process model

Run `prism_initialise_homogeneous.m` to initialise the Gaussian Process model with an initial mean flow and Gaussian-blob covariance.
When you are finished, you can inspect the model using `prism_update_homogeneous.m` to see the current state of the model by setting `b_fit=false` and `b_save=false`.

You should get an estimate of the mean flow and the two-point correlation function of the velocity field that look like this.
Note that the flow field is implicitly periodic.
This means that the flow beyond the bounds of the domain are extrapolated and are unlikely to be accurate.

<img src="figures/epoch0_mean_flow.png" width="800" alt="Mean flow of initial model"/>

<img src="figures/epoch0_correlation.png" width="800" alt="Two-point correlation of initial model"/>

# Reconstruct the velocity field and update the model

Run `prism_reconstruct.m` to reconstruct the velocity field using the initialised model. 
The reconstruction can be repeated after updating the model with new training data by running `prism_update_homogeneous.m`.
If the optional `update_after` flag is set to true, the model will be updated after each reconstruction.

You should be able to see the iterative improvement in the model with each epoch.

<img src="figures/Rij_x1x2_plane_epoch1.png" width="800" alt="Two-point correlation after epoch 1"/>

<img src="figures/Rij_x1x2_plane_epoch2.png" width="800" alt="Two-point correlation after epoch 2"/>

<img src="figures/Rij_x1x2_plane_epoch3.png" width="800" alt="Two-point correlation after epoch 3"/>

<img src="figures/Rij_x1x2_plane_epoch4.png" width="800" alt="Two-point correlation after epoch 4"/>

<img src="figures/Rij_x1x2_plane_epoch5.png" width="800" alt="Two-point correlation after epoch 5"/>


# Plot the reconstructed velocity field

Run `prism_plot_reconstruction.m` to plot the reconstructed velocity field.
You should get output that looks like this

<img src="figures/DS10_example_3D.png" width="800" alt="3D velocity field reconstruction in square prism wake"/>

<img src="figures/DS10_example_2D.png" width="800" alt="2D velocity field reconstruction in square prism wake"/>
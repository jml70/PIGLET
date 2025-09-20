% SCRIPT: run_naive_gp_optimization.m
%
% This script demonstrates how to load training data from .mat files,
% initialize a NaiveGP model with a coarse grid of centers, add the training
% data on-the-fly, perform hyperparameter optimization, and save the
% trained model with metadata.

clear;
clc;
close all;

fprintf('--- Starting NaiveGP Optimization Script ---\n');

%% Input Parameters (Customizable)

% 1. Data Loading Configuration
input_data_base_path = 'data'; % Specify the base directory for your .mat files
% IMPORTANT: Replace 'data' with the actual path to your .mat files.
% Example: input_data_base_path = 'C:\Users\YourUser\Documents\MyProject\GPData';
% Or an absolute path: input_data_base_path = '/home/user/my_gp_data';

input_file_name_pattern = 's%04d.mat'; % The pattern for individual file names within the base_data_path

data_file_idx_start = 1;  % Starting index for data files
data_file_idx_end = 5;    % Ending index for data files (e.g., 512 for full dataset)

% 2. NaiveGP Model Configuration
kernel_scale_initial = 0.1; % Initial guess for the kernel length scale
                                % Adjust based on expected feature size in your data.
                                % A value around 0.1-0.5 of domain size might be reasonable.

num_grid_pts_per_dim = 3;   % Number of grid points for kernel centers along each dimension.
                            % A 3x3x3 grid results in 27 centers.
                            % Increase for higher resolution/complexity, but note it
                            % significantly increases MD and thus computation time.

% 3. Optimization Configuration (passed to NaiveGP.train)
optim_options = struct(...
    'x0_noise_var', 0.01, ...   % Initial guess for noise variance (sigma_eta_sq)
    'x0_weight_var', 1.0, ...   % Initial guess for diagonal elements of L_w (squared)
    'maxIts', 500, ...          % Max iterations for L-BFGS-B (adjust as needed)
    'maxTot', 1000, ...         % Max total evaluations (adjust as needed)
    'printEvery', 10, ...       % Print progress every N iterations
    'factr', 1.0e7, ...         % Stopping criterion (optimality tolerance)
    'pgtol', 1.0e-5, ...        % Stopping criterion (projected gradient tolerance)
    'm', 5, ...                 % Number of corrections to approximate Hessian
    'logfile', 'lbfgsb_naive_gp.log', ... % Log file for L-BFGS-B output
    'fid', 1 ...                   % File ID for output (1 for console)
);

% 4. Save Output Configuration
save_trained_model = true; % Set to true to save the trained GP model
output_model_file_name = 'trained_naive_gp_model.mat'; % Name of the output .mat file (no timestamp in path)
output_directory = 'output'; % Directory to save the trained model

fprintf('Configuration loaded.\n');
fprintf('  Input data path: %s\n', input_data_base_path);
fprintf('  Input file pattern: %s\n', input_file_name_pattern);
fprintf('  Data files range: %d to %d\n', data_file_idx_start, data_file_idx_end);
fprintf('  Initial kernel scale: %f\n', kernel_scale_initial);
fprintf('  Grid points per dimension for centers: %d\n', num_grid_pts_per_dim);
if save_trained_model
    fprintf('  Model will be saved to: %s/%s\n', output_directory, output_model_file_name);
end

%% 1. Determine Input Domain Limits (Pre-scan)
fprintf('Determining input domain limits by scanning data files...\n');

domain_limits = []; % To store 2x3 matrix [min_x min_y min_z; max_x max_y max_z]

% We need to know the domain extent before instantiating NaiveGP to define centers.
% This loop just finds the first valid domain_lim.
for i = data_file_idx_start : data_file_idx_end
    current_file_name_indexed = sprintf(input_file_name_pattern, i);
    full_file_path = fullfile(input_data_base_path, current_file_name_indexed);
    
    if ~exist(full_file_path, 'file')
        % warning('File not found: %s. Skipping for domain determination.', full_file_path);
        continue; % Just skip, might find domain_lim in a later file
    end
    
    data_info = whos('-file', full_file_path);
    if ~ismember('domain_lim', {data_info.name})
        warning('Domain_lim variable not found in %s. Skipping for domain determination.', full_file_path);
        continue;
    end
    
    % Load only the domain_lim variable
    temp_data = load(full_file_path, 'domain_lim');
    domain_limits = temp_data.domain_lim;
    
    if ~isequal(size(domain_limits), [2, 3]) || any(isnan(domain_limits(:))) || domain_limits(1,:) >= domain_limits(2,:)
        error('Invalid domain_lim format in %s. Expected 2x3 matrix with [min; max] coordinates.', full_file_path);
    end
    fprintf('  Input domain limits determined from %s:\n', full_file_path);
    fprintf('    Min: [%f, %f, %f]\n', domain_limits(1,1), domain_limits(1,2), domain_limits(1,3));
    fprintf('    Max: [%f, %f, %f]\n', domain_limits(2,1), domain_limits(2,2), domain_limits(2,3));
    break; % Found domain_lim, no need to check further files for this purpose
end

if isempty(domain_limits)
    error('Could not determine input domain limits from any of the specified data files. Check paths/files.');
end

domain_min_coords = domain_limits(1,:);
domain_max_coords = domain_limits(2,:);

fprintf('Input domain limits determination complete.\n');

%% 2. Set up NaiveGP class with centers on a coarse grid
fprintf('Setting up NaiveGP class with centers on a coarse grid...\n');

% Create a 3D meshgrid for the centers over the determined input domain
x1_grid = linspace(domain_min_coords(1), domain_max_coords(1), num_grid_pts_per_dim);
x2_grid = linspace(domain_min_coords(2), domain_max_coords(2), num_grid_pts_per_dim);
x3_grid = linspace(domain_min_coords(3), domain_max_coords(3), num_grid_pts_per_dim);

[Xg, Yg, Zg] = ndgrid(x1_grid, x2_grid, x3_grid);
X_centers_grid = [Xg(:), Yg(:), Zg(:)]'; % Convert to 3 x M format

M = size(X_centers_grid, 2); % Number of centers
fprintf('  Number of kernel centers (M): %d (from %dx%dx%d grid)\n', M, ...
    num_grid_pts_per_dim, num_grid_pts_per_dim, num_grid_pts_per_dim);

% Instantiate the NaiveGP class
gp = NaiveGP(kernel_scale_initial, 'X_centers', X_centers_grid);

%% 3. Add Training Data (On-the-fly loading and file existence check)
fprintf('Adding training data to the GP model on-the-fly...\n');
num_total_training_sets_added = 0;

for i = data_file_idx_start : data_file_idx_end
    current_file_name_indexed = sprintf(input_file_name_pattern, i);
    full_file_path = fullfile(input_data_base_path, current_file_name_indexed);
    
    % Check file existence in the same loop
    if ~exist(full_file_path, 'file')
        warning('File not found: %s. Skipping this file for training data.', full_file_path);
        continue;
    end
    
    % Load xp and up variables
    data = load(full_file_path, 'xp', 'up');

    % Basic validation of loaded data
    if ~isfield(data, 'xp') || ~isfield(data, 'up') || ~iscell(data.xp) || ~iscell(data.up)
        warning('Expected xp and up to be cell arrays in %s. Skipping this file.', full_file_path);
        continue;
    end

    for j = 1:length(data.xp)
        current_X = data.xp{j};
        current_V = data.up{j};
        
        if size(current_X, 1) ~= 3 || size(current_V, 1) ~= 3
            warning('Expected 3 x N position/velocity data in xp{%d}, up{%d} of %s. Skipping this training set.', j, j, full_file_path);
            continue;
        end
        if size(current_X, 2) ~= size(current_V, 2)
            warning('X and V must have same number of data points in xp{%d}, up{%d} of %s. Skipping this training set.', j, j, full_file_path);
            continue;
        end
        
        gp = gp.addTrainingData(current_X, current_V);
        num_total_training_sets_added = num_total_training_sets_added + 1;
    end
end
fprintf('All %d training sets added to the GP model.\n', num_total_training_sets_added);

%% 4. Perform Optimization
fprintf('Performing hyperparameter optimization...\n');

% The `train` method handles the optimization using L-BFGS-B
gp = gp.train(optim_options);

fprintf('Optimization finished.\n');
fprintf('Optimized Kernel Scale: %f (Note: kernelScale is fixed by constructor for NaiveGP)\n', gp.kernelScale);
fprintf('Optimized L_w (Cholesky factor of Sigma_w) has dimension: %dx%d\n', size(gp.L_w));
fprintf('Optimized Noise Variance (sigma_eta_sq): %f\n', gp.sigma_eta_sq);

%% 5. Save Trained GP Model with Metadata
if save_trained_model
    fprintf('Saving trained GP model and metadata...\n');
    
    % Ensure output directory exists
    if ~exist(output_directory, 'dir')
        mkdir(output_directory);
    end

    % Construct full path for saving, timestamp is now part of metadata, not filename
    save_file_path = fullfile(output_directory, output_model_file_name);

    % Store metadata
    metadata.timestamp = datestr(now, 'yyyymmdd_HHMMSS'); % Still useful in metadata
    metadata.training_start_time = datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss');
    metadata.script_name = mfilename;
    metadata.input_data_base_path = input_data_base_path;
    metadata.input_file_name_pattern = input_file_name_pattern;
    metadata.data_file_idx_start = data_file_idx_start;
    metadata.data_file_idx_end = data_file_idx_end;
    metadata.kernel_scale_initial = kernel_scale_initial;
    metadata.num_grid_pts_per_dim = num_grid_pts_per_dim;
    metadata.optim_options = optim_options;
    metadata.final_kernel_scale = gp.kernelScale; % Note: fixed, but good to store
    metadata.final_sigma_eta_sq = gp.sigma_eta_sq;
    metadata.num_kernel_centers = M;
    metadata.input_domain_limits = domain_limits; % Using domain_limits (2x3)
    metadata.num_total_training_sets_added = num_total_training_sets_added;
    
    % Save the GP object and metadata
    save(save_file_path, 'gp', 'metadata', '-v7.3'); % Use -v7.3 for large objects
    fprintf('Trained GP model and metadata saved to: %s\n', save_file_path);
end

fprintf('--- NaiveGP Optimization Script Finished ---\n');
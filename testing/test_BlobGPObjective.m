function test_BlobGPObjective
% Unit test to check the gradient of BlobGP's trainingObjective function.

    % Add the class folder to path if not already there
    addpath('../core/'); % Adjust this path if your class file is elsewhere

    fprintf('--- Starting Gradient Check Unit Test for BlobGP ---\n');

    %% 1. Instantiate the class with a uniform grid of centers
    fprintf('Setting up BlobGP with a uniform grid of centers...\n');
    
    % Define the unit cube bounds
    min_coord = 0;
    max_coord = 1;

    % Number of points along each dimension for the grid
    num_grid_pts_per_dim = 3; % Creates a 3x3x3 grid = 27 centers

    % Create a 3D meshgrid for the centers
    [Xg, Yg, Zg] = ndgrid(linspace(min_coord, max_coord, num_grid_pts_per_dim));
    X_centers = [Xg(:), Yg(:), Zg(:)]'; % Convert to 3 x M format

    M = size(X_centers, 2); % Number of centers

    % Determine a reasonable length-scale based on center separation
    % For a unit cube with N points per dim, separation is 1/(N-1)
    if num_grid_pts_per_dim > 1
        typical_separation = 1 / (num_grid_pts_per_dim - 1);
    else
        typical_separation = 1.0; % Default if only one point per dim
    end
    l_val = typical_separation * 0.5; % Length-scale related to separation

    % Define a characteristic noise variance
    noiseVariance = 1e-3;

    % Instantiate the GP class
    gp = BlobGP(X_centers, l_val, noiseVariance);
    fprintf('  Number of kernel centers (M): %d\n', M);
    fprintf('  Kernel length-scale (l): %f\n', gp.kernelScale);

    %% 2. Add a handful of random training data
    fprintf('Adding random training data...\n');
    
    num_training_points_set1 = 20;
    num_training_points_set2 = 15; % Add a second set for multi-dataset check

    % Training data set 1
    X_train1 = min_coord + (max_coord - min_coord) * rand(3, num_training_points_set1);
    V_train1 = randn(3, num_training_points_set1); % Gaussian with unit variance
    gp = gp.addTrainingData(X_train1, V_train1);
    fprintf('  Added %d points in training set 1.\n', num_training_points_set1);

    % Training data set 2
    X_train2 = min_coord + (max_coord - min_coord) * rand(3, num_training_points_set2);
    V_train2 = randn(3, num_training_points_set2);
    gp = gp.addTrainingData(X_train2, V_train2);
    fprintf('  Added %d points in training set 2.\n', num_training_points_set2);

    %% 3. Initialize the hyperparameters with some random numbers
    fprintf('Initializing hyperparameters with random values...\n');

    D_out = 3;
    MD = M * D_out;
    num_L_elements = MD * (MD + 1) / 2;
    
    % Random L_w elements (between -1 and 1, for example)
    initial_L_w_vec = 2 * rand(num_L_elements, 1) - 1; 
    
    % Random log(sigma_eta_sq) (e.g., sigma_eta_sq between 0.01 and 1)
    initial_log_sigma_eta_sq = log(0.01 + 0.99 * rand()); 
    
    hyperparams_test = [initial_L_w_vec; initial_log_sigma_eta_sq];
    fprintf('  Initialized %d hyperparameters.\n', length(hyperparams_test));

    %% 4. Numerically evaluate the gradient
    fprintf('Numerically evaluating the gradient (finite differences)...\n');

    epsilon = 1e-6; % Step size for finite differences
    numerical_grad = zeros(size(hyperparams_test));

    % Wrapper for the objective function for numerical differentiation
    objective_wrapper = @(h_vec) gp.trainingObjective(h_vec);

    for i = 1:length(hyperparams_test)
        h_plus          = hyperparams_test;
        h_minus         = hyperparams_test;
        
        h_plus(i)       = h_plus(i) + epsilon;
        h_minus(i)      = h_minus(i) - epsilon;
        
        nll_plus        = objective_wrapper(h_plus);
        nll_minus       = objective_wrapper(h_minus);
        
        numerical_grad(i) = (nll_plus - nll_minus) / (2 * epsilon);
    end
    
    %% 5. Compare with the analytical gradient
    fprintf('Comparing analytical and numerical gradients...\n');
    
    [~, analytical_grad] = gp.trainingObjective(hyperparams_test);

    % Display some comparison points
    fprintf('\n--- Gradient Comparison ---\n');
    fprintf('  Index | Analytical Gradient | Numerical Gradient | Difference | Relative Error\n');
    fprintf('--------------------------------------------------------------------------------\n');
    
    max_diff = 0;
    max_rel_error = 0;

    for i = 1:length(hyperparams_test)
        diff = abs(analytical_grad(i) - numerical_grad(i));
        
        % Avoid division by zero if analytical_grad is very small
        if abs(analytical_grad(i)) > 1e-10
            rel_error = diff / abs(analytical_grad(i));
        else
            rel_error = diff; % If analytical is ~0, absolute difference is more meaningful
        end
        
        fprintf('%7d | %19.6e | %18.6e | %10.2e | %12.2e\n', ...
            i, analytical_grad(i), numerical_grad(i), diff, rel_error);

        max_diff = max(max_diff, diff);
        max_rel_error = max(max_rel_error, rel_error);
    end

    fprintf('--------------------------------------------------------------------------------\n');
    fprintf('Maximum absolute difference: %e\n', max_diff);
    fprintf('Maximum relative error: %e\n', max_rel_error);

    % Assertions for the test
    tolerance_diff = 1e-5; % Absolute tolerance for gradient difference
    tolerance_rel_error = 1e-4; % Relative tolerance

    if max_diff < tolerance_diff || max_rel_error < tolerance_rel_error
        fprintf('Gradient check PASSED: Maximum difference (%e) within tolerance (%e) OR max relative error (%e) within tolerance (%e).\n', ...
            max_diff, tolerance_diff, max_rel_error, tolerance_rel_error);
    else
        fprintf('Gradient check FAILED: Maximum difference (%e) exceeded tolerance (%e) AND max relative error (%e) exceeded tolerance (%e).\n', ...
            max_diff, tolerance_diff, max_rel_error, tolerance_rel_error);
        error('Gradient check failed.'); % Stop execution and indicate failure
    end

    fprintf('--- Gradient Check Unit Test for BlobGP Finished ---\n');

end

% You will need a MATLAB L-BFGS-B implementation for the full class to work.
% The placeholder lbfgsb function will allow this gradient test to run,
% but remember it won't perform actual L-BFGS-B optimization.
% A common one is from Mark Schmidt: https://www.cs.ubc.ca/~schmidtm/Software/L-BFGS-B-Matlab.zip
% Make sure 'lbfgsb.m' and its dependencies are in your MATLAB path.

% To run this test:
% 1. Save the BlobGP class as BlobGP.m
% 2. Save this test script as testGaussianRBFGPGradient.m
% 3. Open MATLAB, navigate to the directory containing these files.
% 4. Run: testGaussianRBFGPGradient
%% Input parameters
rng(1);  % For reproducibility

ell = 0.1;              % Lengthscale
sigma2 = 0.01;         % Observation noise variance
fit_iters = 5;          % Number of EM iterations

nx = 8;                 % Grid size per dimension for kernel centers
n_part = 512;           % number of input points for regression
n_slice = 20;           % Number of points in slice (x1-x2 grid)
x3_slice = 0.5;         % z-plane for visualization

%% Create kernel centers on regular 3D grid in [0, 1]^3
[xg, yg, zg] = ndgrid(linspace(0, 1, nx));
centers = [xg(:)'; yg(:)'; zg(:)'];  % [3 x M]
M = size(centers, 2);

% Instantiate GP model
gp = BlobGP(centers, ell, sigma2);

%% Generate training data from prior
X_train = rand(3, n_part);                      % Random inputs in unit cube
Phi_train = gp.computeDesignMatrix(X_train);  % [3N x 3M]

% Draw prior weights w ~ N(0, Sigma_w)
L_rand = randn(3*M, 3*M);
gp.L_w = chol(L_rand'*L_rand + 1e-4 * eye(3*M), 'lower');
w_true = gp.L_w * randn(3*M, 1);           % [3M x 1]

% Sample realisation and add Gaussian noise
eta = sqrt(sigma2) * randn(3*n_part, 1);
V_train = reshape(Phi_train * w_true + eta, 3, n_part);  % [3 x N]

%% Predict velocity field on a 2D slice at x3 = 0.5
x1v = linspace(0, 1, n_slice);
[x1g, x2g] = ndgrid(x1v, x1v);
X_slice = [x1g(:), x2g(:), x3_slice * ones(n_slice^2,1)]';  % [3 x n^2]

% True velocity (noiseless) at slice points
Phi_slice = gp.computeDesignMatrix(X_slice);     % [3n^2 x 3M]
v_true_slice = reshape(Phi_slice * w_true, 3, []);  % [3 x n^2]

% GP prediction at slice points
v_pred_mean = gp.predict(X_slice, X_train, V_train);          % [3 x n^2]

%% Plot 2D vector field on the slice (x3 = 0.5)
figure(1);
clf;
quiver(X_slice(1,:), X_slice(2,:), ...
       v_true_slice(1,:), v_true_slice(2,:), ...
       'r', 'LineWidth', 1.2); 
hold on;
quiver(X_slice(1,:), X_slice(2,:), ...
       v_pred_mean(1,:), v_pred_mean(2,:), ...
       'k', 'LineWidth', 0.5);
axis equal tight;
xlabel('x_1'); ylabel('x_2');
title('Velocity field on plane x_3 = 0.5');
legend('Sampled realization (red)', 'GP predicted mean (blue)');

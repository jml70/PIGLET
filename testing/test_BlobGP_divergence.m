function testSolenoidalRBF()
    % Parameters
    ell     = .4;
    sigma2  = 0.0;  % No noise needed
    grid_n  = 100;   % Grid resolution per dimension
    eps_threshold = 1e-3;

    % Define RBF center at cube center
    center = [0.5; 0.5; 0.5];
    gp = BlobGP(center, ell, sigma2);

    % Random weight vector
    w = randn(3, 1);

    % Create uniform 3D grid on [0,1]^3
    x = linspace(0, 1, grid_n);
    [X, Y, Z] = ndgrid(x, x, x);
    X_query = [X(:)'; Y(:)'; Z(:)'];  % [3 x N]

    % Evaluate velocity field on grid
    Phi = gp.computeDesignMatrix(X_query);  % [3N x 3M] = [3N x 3]
    v = reshape(Phi * w, 3, []);            % [3 x N]

    % Reshape field into 4D tensor: [nx x ny x nz x 3]
    Vx = reshape(v(1,:), grid_n, grid_n, grid_n);
    Vy = reshape(v(2,:), grid_n, grid_n, grid_n);
    Vz = reshape(v(3,:), grid_n, grid_n, grid_n);

    % Compute divergence via central differences
    dx = x(2) - x(1);
    [dVx_dy, dVx_dx, dVz_dz] = gradient(Vx, dx, dx, dx);
    [dVy_dy, dVy_dx, dVy_dz] = gradient(Vy, dx, dx, dx);
    [dVz_dy, dVz_dx, dVz_dz] = gradient(Vz, dx, dx, dx);

    div = dVx_dx + dVy_dy + dVz_dz;
    max_div = max(abs(div(2:end-1,2:end-1,2:end-1)), [], 'all');

    % Display and assert
    fprintf('Max divergence: %.2e\n', max_div);
    assert(max_div < eps_threshold, 'Field is not numerically solenoidal');
    disp('✅ Passed: Incompressible RBF is numerically divergence-free');
end

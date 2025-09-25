% Unit test for chebyshev.m (using Chebyshev-Gauss points)
% This script verifies the spectral accuracy of the Dx and Dxx operators.

% Number of points. Increase N for a more rigorous test.
N = 64; 
n_points = N + 1;

fprintf('--- Unit Test for chebyshev.m ---\n');
fprintf('Testing with N = %d Chebyshev-Gauss points.\n\n', n_points);

% Get the grid and differentiation matrices
[x, Dx, Dxx] = chebyshev(N);

% Initialize error tracking
max_err_Dx = 0;
max_err_Dxx = 0;

% Loop through Chebyshev polynomials T_k(x) up to degree N
for k = 0:N
    % Define the k-th Chebyshev polynomial, T_k(x) = cos(k*acos(x))
    T_k = cos(k * acos(x));

    % True first derivative of T_k(x)
    % The formula is T'_k(x) = k * U_{k-1}(x), where U is the Chebyshev
    % polynomial of the second kind.
    if k == 0
        T_k_prime_true = zeros(size(x));
    else
        % We use the definition U_{k-1}(cos(theta)) = sin(k*theta)/sin(theta)
        theta = acos(x);
        sin_theta = sin(theta);
        
        % Avoid division by zero at theta=0 or pi (x=1 or -1) by checking for
        % points near boundaries, but Chebyshev-Gauss points don't include them.
        T_k_prime_true = k * (sin(k * theta) ./ sin_theta);
    end

    % Computed first derivative using the Dx matrix
    T_k_prime_computed = Dx * T_k;

    % Calculate the error
    err_Dx = max(abs(T_k_prime_true - T_k_prime_computed));
    max_err_Dx = max(max_err_Dx, err_Dx);
    
    % True second derivative of T_k(x)
    % The formula is T''_k(x) = (k^2 / (1-x^2)) * T_k(x) + (x/(1-x^2)) * T'_k(x)
    if k == 0 || k == 1
        T_k_double_prime_true = zeros(size(x));
    else
        T_k_double_prime_true = ((k^2 ./ (1 - x.^2)) .* T_k) - (x ./ (1 - x.^2)) .* T_k_prime_true;
    end
    
    % Computed second derivative using the Dxx matrix
    T_k_double_prime_computed = Dxx * T_k;

    % Calculate the error
    err_Dxx = max(abs(T_k_double_prime_true - T_k_double_prime_computed));
    max_err_Dxx = max(max_err_Dxx, err_Dxx);

    fprintf('T_%d(x) - Max Error Dx: %e, Max Error Dxx: %e\n', k, err_Dx, err_Dxx);
end

fprintf('\n--- Test Summary ---\n');
fprintf('Overall Maximum Error for Dx: %e\n', max_err_Dx);
fprintf('Overall Maximum Error for Dxx: %e\n', max_err_Dxx);

% Check for spectral accuracy (errors should be close to machine epsilon)
% A typical tolerance for double precision is around 1e-12
tolerance = 1e-12;
if max_err_Dx < tolerance && max_err_Dxx < tolerance
    fprintf('\nTest passed! The derivative operators are spectrally accurate.\n');
else
    fprintf('\nTest failed! The maximum errors exceed the tolerance.n');
end
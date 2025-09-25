function test_chebdiff()
%TEST_CHEBDIFF  Unit test for chebdiff.m
%
%   Verifies that Dx correctly differentiates Chebyshev polynomials
%   T_n(x), whose derivatives are n*U_{n-1}(x).

    tol = 1e-12;   % tolerance for relative error
    N = 64;     % polynomial degree for differentiation test
    
    [x, Dx] = chebdiff(N);

    % Loop over polynomial degree
    for n = 0:N
        % Chebyshev polynomial T_n(x) at nodes
        Tn = cos(n*acos(x));

        % Numerical derivative from chebdiff
        dTn_num = Dx * Tn;

        % Exact derivative: n*U_{n-1}(x)
        if n == 0
            dTn_exact = zeros(size(x));
        else
            dTn_exact = n * sin(n*acos(x)) ./ sqrt(1 - x.^2);
        end

        % Relative error
        err = norm(dTn_num - dTn_exact, inf) / max(1, norm(dTn_exact, inf));

        fprintf('Grid N=%2d, T_%d(x): error = %.2e\n', N, n, err);

        % Check tolerance
        assert(err < 1e-8, ...
            sprintf('Derivative of T_%d failed at N=%d (err=%.2e)', n, N, err));
    end

    fprintf('All tests passed.\n');
end

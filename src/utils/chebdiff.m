function [x, Dx] = chebdiff(N)
%CHEBDIFF  Chebyshev differentiation matrix on Chebyshev-Gauss points.
%   [x, Dx] = chebdiff(N)
%   x   - (N+1)x1 vector of Chebyshev-Gauss nodes:
%           x_j = cos((2*j+1)*pi/(2*(N+1))), j = 0..N
%   Dx  - (N+1)x(N+1) differentiation matrix so v = Dx*u approximates du/dx.
%
%   Works for N >= 0. For N==0 returns x=0, Dx = 0.

    if N < 0 || floor(N)~=N
        error('N must be a nonnegative integer.');
    end

    if N == 0
        x = 0;
        Dx = 0;
        return;
    end

    j = (0:N)';                       % indices
    theta = (2*j+1)*pi/(2*(N+1));     % angles
    x = cos(theta);                   % Chebyshev-Gauss nodes

    % Barycentric weights (up to a common scaling)
    w = (-1).^j .* sin(theta);        % w_j = (-1)^j * sin(theta_j)

    % Build differentiation matrix using barycentric formula:
    % D_ij = w_j / ( w_i * (x_i - x_j) ), i ~= j
    % D_ii = - sum_{j~=i} D_ij
    X = repmat(x,1,N+1);
    dX = X - X.';                     % differences, zero on diagonal

    W = (1./w) * (w.');               % W_ij = w_j / w_i

    % avoid division by zero on diagonal by temporarily adding eye
    dXsafe = dX + eye(N+1);
    Dx = W ./ dXsafe;

    % set diagonal entries to zero (they were w_i/w_i / 1 = 1)
    Dx(eye(N+1)==1) = 0;

    % set diagonal so rows sum to zero (D_ii = -sum_{j~=i} D_ij)
    Dx = Dx - diag(sum(Dx,2));
end

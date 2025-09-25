function [x, Dx, Dxx] = chebyshev(N)
%   chebyshev Computes Chebyshev differentiation matrices for Chebyshev-Gauss points.
%   [x, Dx, Dxx] = chebdif(N) computes the Chebyshev-Gauss points x, and
%   the first (Dx) and second (Dxx) derivative matrices for a function
%   defined on these points.
%
%   Input:
%       N - The degree of the last polynomial, so the number of points is N+1.
%
%   Outputs:
%       x   - A column vector of N+1 Chebyshev-Gauss points.
%       Dx  - An (N+1) x (N+1) matrix for the first derivative.
%       Dxx - An (N+1) x (N+1) matrix for the second derivative.
%
%   Note: The differentiation matrices are constructed based on the
%   formulas derived from the Lagrange interpolation polynomial on the
%   Chebyshev-Gauss points. This method does not include the endpoints
%   -1 and 1 in the grid.

if N == 0
    x = 0;
    Dx = 0;
    Dxx = 0;
    return
end

% Chebyshev-Gauss points (zeros of T_{N+1}(x))
% x_i = cos( (2i+1)/(2N+2) * pi ) for i = 0, ..., N
i = 0:N;
x = cos(pi * (2*i + 1) / (2*(N+1)))';

% First derivative matrix Dx
n = N + 1;
X = repmat(x, 1, n);
dX = X - X';
c = (-1).^i';
Dx = (c * (1./c)') ./ dX;

% Set diagonal elements of Dx to zero
Dx(1:n+1:end) = 0;

% Recalculate diagonal elements to ensure row sums are zero
for j = 1:n
    Dx(j, j) = -sum(Dx(j, [1:j-1, j+1:n]));
end

% Second derivative matrix Dxx
Dxx = Dx^2;

end
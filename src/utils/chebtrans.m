function C = chebtrans(N)
%chebtrans Computes the matrix operator to transform function values at
%   Chebyshev-Gauss points to Chebyshev coefficients.
%
%   Input:
%       N - The number of intervals, so the number of points is N+1.
%
%   Output:
%       C - An (N+1) x (N+1) matrix operator such that C*u returns the
%           Chebyshev coefficients.
%
%   This matrix is based on the Discrete Cosine Transform of type 2 (DCT-II).

n_points = N + 1;

% Initialize the (N+1) x (N+1) matrix
C = zeros(n_points, n_points);

% Chebyshev-Gauss points (zeros of T_{N+1}(x))
% The points are x_j = cos( (2j+1)/(2(N+1)) * pi ) for j = 0, ..., N
j_indices = (0:N);
x = cos(pi * (2*j_indices + 1) / (2*n_points));

% The coefficients are given by the discrete transform:
% U_k = (2/(N+1)) * sum_{j=0}^{N} u_j * T_k(x_j)
% where T_k(x_j) = cos( k * acos(x_j) ) = cos( k * (2j+1)pi/(2(N+1)) )

for k = 0:N
    % T_k(x_j) for all j
    Tk_at_xj = cos( k * (2*j_indices + 1) * pi / (2*n_points) );
    
    % The k-th row of the matrix C is the transpose of the scaled T_k values
    C(k+1, :) = (2/n_points) * Tk_at_xj;
end

% The first coefficient, U_0, has a special scaling factor
C(1, :) = C(1, :) / 2;

end
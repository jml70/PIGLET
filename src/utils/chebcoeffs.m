function C = chebcoeffs(u)
%chebcoeffs Computes the Chebyshev coefficients from function values.
%   C = chebcoeffs(u) computes the Chebyshev coefficients for a function
%   sampled at the Chebyshev-Gauss-Lobatto points.
%
%   Input:
%       u - A vector of function values u_i = u(x_i), where x_i are the
%           Chebyshev-Gauss-Lobatto points.
%
%   Output:
%       C - A vector of the Chebyshev coefficients.
%function C = chebcoeffs(u)
%chebcoeffs Computes the Chebyshev coefficients from function values
%   at Chebyshev-Gauss points.
%
%   Input:
%       u - A vector of function values u_i = u(x_i), where x_i are the
%           Chebyshev-Gauss points.
%
%   Output:
%       C - A vector of the Chebyshev coefficients.
%
%   The function uses the Discrete Cosine Transform (DCT) of type 2.

N = length(u) - 1;
if N == 0
    C = u;
    return;
end

% The Chebyshev coefficients for function values on Chebyshev-Gauss points
% are given by the Discrete Cosine Transform of type II (DCT-II).
% C_k = sqrt(2/N) * sum_{j=0}^{N-1} u_j * cos(pi*k*(j+0.5)/N)
% For our N+1 points, the formula becomes:
% C_k = sqrt(2/(N+1)) * sum_{j=0}^{N} u_j * cos(pi*k*(j+0.5)/(N+1))

% MATLAB's built-in dct() function computes the DCT-II.
C = dct(u, N+1);

% The standard definition of coefficients might need a scaling factor.
% The DCT-II definition typically has a scaling of sqrt(2/N) or 2/N.
% For Chebyshev series, the standard definition is:
% a_k = (2/pi) * integral(-1,1) (u(x)*T_k(x)/sqrt(1-x^2)) dx
% The discrete approximation uses the Chebyshev-Gauss quadrature weights,
% which are all equal to pi/(N+1).
% The discrete formula is:
% c_k = (2/(N+1)) * sum_{j=0}^N u_j * T_k(x_j)

% The MATLAB dct() function returns a vector with a scaling of sqrt(2*(N+1)).
% To get the standard coefficients, we need to apply the correct scaling.
C = (2/(N+1)) * C;
C(1) = C(1) / 2; % Special case for the first coefficient.

end
%   The function uses the Discrete Cosine Transform (DCT) of type 1.

n = length(u) - 1;
if n == 0
    C = u;
    return;
end

% Use the DCT-I to compute the Chebyshev coefficients.
% The MATLAB function dct() computes the DCT-II by default, so we need
% to use the fft() function to compute the DCT-I.

% Apply the DCT-I to the input vector u.
% The standard definition of the DCT-I for N+1 points is:
% C_k = (2/N) * sum_{j=0}^{N}'' u_j * cos(pi*j*k/N)
% The ' symbol on the sum indicates that the first and last terms are
% multiplied by 1/2.
% This can be efficiently computed using the FFT.

y = [u; flipud(u(2:end-1))]; % Create a symmetric vector for the FFT
F = real(fft(y)); % Compute the FFT
C = F(1:(n+1))' / (n); % Extract the coefficients and scale

% Adjust the first and last coefficients due to the sum definition.
C(1) = C(1) / 2;
C(n+1) = C(n+1) / 2;

end
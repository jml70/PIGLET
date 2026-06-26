function [fi,f1i,f2i,f3i] = sspl(x,y,xi,f_cut)
	% [fi,f1i,f2i,f3i,pp] = sspl(x,y,xi,f_cut)
	% construct a third order smoothing spline fit to the function y(x)
	% using a third order derivative penalty. 
	%
	% The interpolating polynomial, f(x), minimises the function
	%	sum( (f(x_i) - y_i)^2 ) + lambda * fs * int( f'''(x)^3 , x, x_1, x_N)
	% where
	%	fs = (N-1)/(x_N - x_1)
	% y(x) is specified at set of N discrete points by the vectors x and y.
	% Values in x must be monotonic increasing.
	%
	% f(x) and its first, second and third derivatives are evaluated at xi
	% and returned in fi, f1i, f2i and f3i
	% 
	% The smoothing parameter lambda specifies a tradeoff between closeness
	% and smoothness of fit. lambda = 0 corresponds to an interpolating
	% spline, whilst lambda = inf corresponds to a least squares
	% quadratic polynomial fit. 
	%
	% Approximately, the smoothing spline behaves as a linear Butterworth
	% filter with cutoff frequency defined by
	%		lambda = 1 / (2 * pi * f_cut)^6
	% For reasons of numerical stability, it is recommended to use 
	% f_cut < f_nyq, where f_nyq is the Nyquist frequency of the signal
	%
	% Author:		John Lawson 
	% Email:		j.m.lawson@soton.ac.uk
	% References:	Lawson, J.M., Bodenschatz, E., Lalescu, C.C. et al. 
	% 				Bias in particle tracking acceleration measurement. 
	%  				Exp Fluids 59, 172 (2018). 
	% 				https://doi.org/10.1007/s00348-018-2622-0
	arguments
		x       (1,:) double
		y       (:,:) double
		xi      (1,:) double
		f_cut   (1,1) double {mustBePositive}
	end
	
	%% sanity check input
	N						= length(x);
	assert(N >= 4, 'At least 4 points are required for cubic spline fitting');
    assert(size(y,2) == N, 'length of y must match length of x');
	
	%% build B-spline basis
	dx						= x(2:end) - x(1:end-1);
	dxbar					= (x(end) - x(1)) / (N-1);
	knots					= augknt(x, 4); % k=4 for cubic B-spline
	[B, B1, B2, B3]			= bspl(knots, x);
    % use full matrix arithmetic for small matrices
    % this is because evaluation of B'*B is more efficient for dense
    % matrices when N is small
    if N < 30
        B                   = full(B);
        B3                  = full(B3);
    end

	%% fit B-spline with third order penalty
    lambda 					= 1 / (2 * pi * f_cut)^6;
	
    % this is the direct solution of the normal equations
    %   (B'B + lambda * B3' * Delta * B3)*c = y
    % BtB						= B.' * B;
	% Delta					= spdiags([dx,0] / dxbar, 0, N, N);
	% M						= B3.' * Delta * B3;
	% Bty						= B.' * y';
	% L						= BtB + lambda*M;
	% c						= L \ Bty;
    
    % this solves the regularised least squares problem
    %   (B'B + lambda * B3' * Delta * B3)*c = y
    % but without formulating the normal equations directly
    Delta					= spdiags([dx,0] / dxbar, 0, N, N);
    A                       = [B; sqrt(lambda*Delta)*B3];
    b                       = [y'; zeros(size(y'))];
    c                       = A \ b;
	
	%% evaluate at xi
    % avoid repeated calls to bspl if x and xi are same
    if isequal(xi, x)
        [Bi,B1i,B2i,B3i]    = deal(B,B1,B2,B3);
    else
	    [Bi,B1i,B2i,B3i]	= bspl(knots, xi);
    end
	fi						= (Bi*c)';
	f1i						= (B1i*c)';
	f2i						= (B2i*c)';
	f3i						= (B3i*c)';
end

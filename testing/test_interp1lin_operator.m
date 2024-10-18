%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% test interp1lin operator

n_x = 100;
n_i = 1000;

%% test
% signal
x       = linspace(0, 1, n_x);
f       = randn([1 n_x]);
% random points to sample at, including extrapolation
xi      = rand([1 n_i])*2 + 0.5;

% interpolation with interp1
fi      = interp1(x, f, xi, 'linear', 'extrap');

% interpolation with operator
C       = interp1lin_operator(x, xi);
fi_lin  = (C * f(:)).';

%% evaluate error
fprintf('residual:\n')
disp(norm(fi - fi_lin));
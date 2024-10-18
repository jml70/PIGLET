addpath([pwd '/fastBSpline']);

n_break     = 50;
n_query     = 50^2;
order       = 3;
k           = order+1;

breaks      = linspace(0,1,n_break);
knots       = augknt(breaks, k);
tau_i       = sort(rand(1,n_query));

fprintf('MATLAB:\n');
tic;
B0_ref      = spcol(knots, k, tau_i);
toc;
n_basis     = size(B0_ref,2);

fprintf('fastBSpline:\n');
tic;
spl         = fastBSpline(knots, zeros(1,n_basis));
B0          = spl.getBasis(tau_i);
toc;


norm(B0-B0_ref,'fro')
norm(B0, 'fro')
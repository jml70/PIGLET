addpath([pwd '/../fastBSpline']);

n_break     = 65;
n_query     = 1e6;
order       = 3;
k           = order+1;

breaks      = linspace(0,1,n_break);
knots       = augknt(breaks, k);
tau_i       = sort(rand(1,n_query)*2-1);

fprintf('spcol:\n');
tic;
B0_ref      = spcol(knots, k, tau_i, 'sparse');
t_matlab = toc;
n_basis     = size(B0_ref,2);
fprintf('took %gs\n', t_matlab);

fprintf('fastBSpline:\n');
tic;
spl         = fastBSpline(knots, ones(n_basis,1));
B0          = spl.getBasis(tau_i);
t_mex = toc;

fprintf('took %gs\n', t_mex);
fprintf('speedup %g x\n', t_matlab/t_mex)

norm(B0-B0_ref,'fro')

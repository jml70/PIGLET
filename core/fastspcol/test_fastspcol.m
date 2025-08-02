n_break     = 65;
n_query     = 1e6;
order       = 3;
k           = order+1;

breaks      = linspace(0,1,n_break);
knots       = augknt(breaks, k);
tau_i       = sort(randn(1,n_query)*2-1);

%% reference: MATLAB spcol
fprintf('spcol:\n');
tic;
B_ref       = spcol(knots, k, brk2knt(tau_i,2), 'sparse');
B0_ref      = B_ref(1:2:end,:);
B1_ref      = B_ref(2:2:end,:);
t_matlab = toc;
n_basis     = size(B0_ref,2);
fprintf('took %gs\n', t_matlab);

%% test: fastspcol
fprintf('fastspcol:\n');
tic;
B0          = fastspcol(knt2brk(knots), k, tau_i);
B1          = fastspcol(knt2brk(knots), k, tau_i, 1);
B0=B0';
B1=B1';
t_mex = toc;

%% report
fprintf('took %gs\n', t_mex);
fprintf('speedup %g x\n', t_matlab/t_mex)

norm(B0-B0_ref,'fro')
norm(B1-B1_ref,'fro')

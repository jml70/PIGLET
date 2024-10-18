%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% test solution of linear least squares with equality constraints using
% lsqlineq

n_variables     = 1024;
n_observations  = 16*n_variables;
n_constraints   = 16;
SNR             = inf;

%% build up random system
% some random constraints
x0_ref          = randn(n_variables,1);% + 1i*randn(n_variables,1);
A               = sprand(n_constraints, n_variables, 0.1);
b               = A*x0_ref;
% some random observations
C               = sprand(n_observations, n_variables, 4/n_variables);
d               = C*x0_ref;
% add noise
noise_var       = rms(d)^2 / SNR;
d_noisy         = d + sqrt(noise_var)*randn(n_observations,1);
CtC             = C'*C;
Ctd             = C'*d_noisy;

fprintf('||A*x0 - b|| = %g\n', norm(A*x0_ref - b));

%% solve
fprintf('lsqlineq:\n');
tic;
x0              = lsqlineq2(CtC, Ctd, A, b);
toc;
%x0_double       = lsqlineq2(CtC, cat(3,Ctd,Ctd), A, b);
fprintf('||x0 - x^|| = %g\n', norm(x0-x0_ref));
fprintf('||A*x^ - b|| = %g\n', norm(A*x0 - b));

%% compare to MATLAB
tic;
x0_matlab       = lsqlin(CtC, Ctd, [], [], A, b);
toc;
fprintf('MATLAB:\n');
fprintf('||x0 - x^|| = %g\n', norm(x0_matlab-x0_ref));
fprintf('||A*x^ - b|| = %g\n', norm(A*x0_matlab - b));

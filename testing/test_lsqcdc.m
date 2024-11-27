%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% test solution of diagonal matrix equation C*D*C' = Y

M = 201;
N = 400;

%%
d = randn(N,1).^2;
D = diag(d);
C = randn(M,N);
Y0= C*D*C';
Y = Y0 + 0*randn(M);

%% solve
tic;
d0 = lsqCDCnonneg(C, Y);
toc;

fprintf('||Y||=%g\n', norm(Y,'fro'));
fprintf('||Y-Y0||=%g\n', norm(Y-Y0,'fro'))
fprintf('||d-d0||=%g\n', norm(d-d0,'fro'));
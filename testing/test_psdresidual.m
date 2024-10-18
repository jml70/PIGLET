%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% unit test for psdresidual

N = 200;
Niter=1000;

%% generate random positive definite matrix
rng(0);
sigma = 1 + rand(N,1);
X = randn(N);
X = tril(X);
X = X - diag(diag(X)) + abs(diag(diag(X)));% ensure leading diagonal is positive
L = tril(X,0) + 1i*triu(X,1).';
J = L*L';
S = diag(sigma);
Y = S*J*S;
lamY = sort(real(eig(Y)));

%evaluate a small perturbation away from solution Y=Yplus
dX      = randn(N)*1e-4;   % generate a perturbation that ensures X is positive diagonal
dXdiag  = max(diag(dX), -diag(X));
dX      = dX - diag(dX) + diag(dXdiag);
Xplus   = X + dX;
assert(min(diag(Xplus)) > 0, 'perturbation is not positive on diagonal')
Lplus   = tril(Xplus,0) + 1i*triu(Xplus,1).';
Jplus   = Lplus * Lplus';
Yplus   = S*Jplus*S;

%% evaluate performance
[res0, grad] = psdresidual(X(:), Y, sigma);
[res1, ~] = psdresidual(Xplus(:), Y, sigma);
res1_ref  = norm(Yplus-Y, 'fro')^2;
fprintf('at X=X0:\n');
fprintf('norm of residual: %g\n', res0);
fprintf('norm of gradient: %g\n', norm(grad));
fprintf('at X=X0+dX:\n');
fprintf('norm of residual: %g\n', res1);
fprintf('expected          %g\n', res1_ref);
fprintf('error in residual %g %%\n', (res1-res1_ref)/res1_ref*100)

%% evaluate gradient accuracy
fprintf('evaluating gradient at Y=0:\n');
Y0=2*Y;
[res0, grad0] = psdresidual(X(:), Y0, sigma);      % residual at X
gradFD        = zeros(N^2,1);
step          = 1e-4;
for i = 1 : N^2
    dX        = zeros(N^2,1);
    dX(i)     = step;
    res1      = psdresidual(X(:)+dX(:), Y0, sigma);
    res0      = psdresidual(X(:)-dX(:), Y0, sigma);
    gradFD(i) = (res1-res0) / (2*step); 
end

fprintf('|G|    = %g\n', norm(grad0));
fprintf('|G| ref= %g\n', norm(gradFD));
fprintf('error  = %g %%\n', norm(gradFD-grad0));

%% compare gradient
figure(1);
clf;
plot(gradFD, grad0, 'k.');

%% evaluate speed
tic;
%X=gpuArray(X);
%Y=gpuArray(Y);
%sigma=gpuArray(sigma);
for it=1:Niter
    [res, grad] = psdresidual(X(:), Y, sigma);
end
t_end=toc;
fprintf('%d iterations took %gs\n', Niter, t_end);
fprintf('took %g s per call\n', t_end/Niter)


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% unit test idftresidual
% test evaluation of residual and gradient using idftresidual

%% input parameters
M       = 512;
N       = 2*M+1;% number of Fourier transform
n_basis = 200;   % size of observables 
n_modes = 200;   % size of POD modes

rng(0);
%% build weights
rho     = rand(N,1);% xcorr(ones(M+1,1));
C       = zeros(n_basis, n_modes, N);
for p = 1 : N
    % weights at C=1 must be real
    % C must also be positive definite
    S       = randn(n_basis) + 1i*randn(n_basis)*(p~=1);
    [Q,D]   = eig(S+S');
    Cfull   = Q*abs(D)*Q';
    C(:,:,p) = Cfull(:, 1:n_modes);
end

%% construct solution
% X 
X       = randn(n_modes, n_modes, N);
Y       = randn(n_basis, n_basis, N);
for p = 1 : N
    % ensure diagonal is always positive
    Xpos    = X(:,:,p);
    Xdiag   = abs(diag(Xpos));
    Xpos    = Xpos - diag(diag(Xpos)) + diag(Xdiag);
    % Cholesky decomposition
    X_upper = triu(Xpos, 1);
    X_lower = tril(Xpos, 0);
    L       = X_lower + 1i*X_upper.';
    % evaluate model
    CL      = C(:,:,p)*L;
    Y(:,:,p)= CL * CL';
    X(:,:,p)= Xpos;
end


%% evaluate residual
tic;
[res0, grad0] = dftresidual(X(:), Y, C, rho);
toc;
fprintf('at X=X0\n');
fprintf('|R|        = %g\n', res0);
fprintf('|dR/dX|    = %g\n', norm(grad0));

%% evaluate gradient of residual
n_vars  = numel(X); % number of independent variables
gradFD  = zeros(n_vars,1);
step    = 1e-5*rms(X(:));

Y1      = rms(Y(:)) * randn(size(Y));%0*Y;
[res1,grad1] = dftresidual(X(:), Y1, C, rho);

fprintf('evaluating gradient at Y=Y1\n');

for i = 1 : n_vars
    dX  = zeros(n_vars,1);
    dX(i)=step;
    res_plus = dftresidual(X(:)+dX, Y1, C, rho);
    res_minus= dftresidual(X(:)-dX, Y1, C, rho);
    gradFD(i)= (res_plus-res_minus)/(2*step);
end

err = grad1 - gradFD;

fprintf('|R|            = %g\n', res1);
fprintf('|dR/dX| ref    = %g\n', norm(grad1));
fprintf('|dR/dX| fd     = %g\n', norm(gradFD));
fprintf('|dR/dX| error  = %g\n', norm(err));

%% plot
figure(1);
clf;
plot(grad1(:), gradFD(:), '.');
hold on;
x=[min(grad1) max(grad1)];
plot(x,x,'k-');

dRdX    = reshape(grad1, [n_modes n_modes N]);
dRdX_fd = reshape(gradFD,[n_modes n_modes N]);
for i = 1:N
    dRdXi =     (dRdX(:,:,i));
    dRdXi_fd=   (dRdX_fd(:,:,i));
    legstr=sprintf('M=%d',i-1);
    plot(dRdXi(:), dRdXi_fd(:), '.', 'DisplayName', legstr);
    fprintf('error in mode %d= %.3g\n', i, norm(dRdXi-dRdXi_fd,'fro'));
end

axis equal tight;
legend;

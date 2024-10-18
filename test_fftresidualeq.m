%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% unit test fftresidualeq
% test evaluation of residual and gradient using fftresidualeq

%% input parameters
M       = 8;
N       = 2*M+1;% number of Fourier transform
n_basis = 10;   % size of observables 
n_modes = 10;   % size of POD modes
n_v     = n_basis; % number of variance constraints
rng(0);

%% build weights
rho     = xcorr(ones(M+1,1));
C       = zeros(n_basis, n_modes, M+1);
W       = zeros(n_v, n_modes, M+1);
for p = 1 : M+1
    % weights C at p=1 must be real
    % C must also be positive definite
    S       = randn(n_basis) + 1i*randn(n_basis)*(p~=1);
    [Q,D]   = eig(S+S');
    Cfull   = Q*abs(D)*Q';
    C(:,:,p) = Cfull(:, 1:n_modes);
    % weights at p=1 must be real
    W(:,:,p)= randn(n_v, n_modes) + 1i*randn(n_v, n_modes)*(p~=1);
end


%% construct solution
% X 
X       = randn(n_modes, n_modes, M+1);
Y       = randn(n_basis, n_basis, M+1);
G       = zeros(n_basis, n_basis, M+1);
for p = 1 : M+1
    % ensure diagonal is always positive
    Xpos    = X(:,:,p);
    Xdiag   = abs(diag(Xpos));
    Xpos    = Xpos - diag(diag(Xpos)) + diag(Xdiag);
    % ensure p=1 mode has real coefficients
    X_upper = triu(Xpos, 1);
    X_lower = tril(Xpos, 0);
    if p == 1
        X_upper = 0*X_upper;
    end
    Xpos    = X_lower + X_upper;
    L       = X_lower + 1i*X_upper.';
    % evaluate model
    CL      = C(:,:,p)*L;
    Y(:,:,p)= CL * CL';
    X(:,:,p)= Xpos;
    % evaluate model variance
    WL      = W(:,:,p)*L;
    G(:,:,p)= WL*WL';
end
% model variance
R       = ifft(G, N, 3, 'symmetric');
v       = diag(R(:,:,1)); % variance at x=0

%% evaluate residual
tic;
lambda0       = ones(n_v,1);
[res0, grad0] = fftresidualeq([lambda0; X(:)], Y, C, rho, W, v);
toc;
fprintf('at X=X0\n');
fprintf('|R|        = %g\n', res0);
fprintf('|dR/dX|    = %g\n', norm(grad0));

%% evaluate gradient of residual
n_vars  = numel(X) + n_v; % number of independent variables
gradFD  = zeros(n_vars,1);
step    = 1e-5*rms(X(:));

Y1      = rms(Y(:))*randn(size(Y)); % arbitrary Y
Y1      = Y1 + permute(Y1, [2 1 3]);% but must be symmetric
lambda1 = randn(n_v,1); % random lagrange multiplier
v1      = randn(n_v,1);% arbitrary v
Xlambda1= [lambda1; X(:)];
[res1,grad1] = fftresidualeq(Xlambda1, Y1, C, rho, W, v1);
gradL   = grad1(1:n_v);% gradient wrt Lagrange multiplier
gradX   = reshape(grad1((n_v+1):end), size(X)); % gradient wrt. X

fprintf('evaluating gradient at Y=Y1\n');

for i = 1 : n_vars
    dX  = zeros(n_vars,1);
    dX(i)=step;
    res_plus = fftresidualeq(Xlambda1(:)+dX, Y1, C, rho, W, v1);
    res_minus= fftresidualeq(Xlambda1(:)-dX, Y1, C, rho, W, v1);
    gradFD(i)= (res_plus-res_minus)/(2*step);
end
gradLFD = gradFD(1:n_v);
gradXFD = reshape(gradFD(n_v+1:end), size(X)); % finite difference of gradient wrt. X

% error in gradients
errX    = gradX - gradXFD;
errL    = gradL - gradLFD;

fprintf('|R|            = %g\n', res1);
fprintf('|dR/dX| ref    = %g\n', norm(gradX(:)));
fprintf('|dR/dX| fd     = %g\n', norm(gradXFD(:)));
fprintf('|dR/dX| error  = %g\n', norm(errX(:)));
fprintf('|dR/dL| ref    = %g\n', norm(gradL));
fprintf('|dR/dL| fd     = %g\n', norm(gradLFD));
fprintf('|dR/dL| error  = %g\n', norm(errL));

%% plot
figure(1);
clf;
plot(gradX(:), gradXFD(:), '.');
hold on;
x=[min(gradX(:)) max(gradX(:))];
plot(x,x,'k-');


dRdX    = reshape(gradX  , [n_modes n_modes M+1]);
dRdX_fd = reshape(gradXFD, [n_modes n_modes M+1]);
for i = 1:M+1
    dRdXi =     (dRdX(:,:,i));
    dRdXi_fd=   (dRdX_fd(:,:,i));
    legstr=sprintf('M=%d',i-1);
    plot(dRdXi(:), dRdXi_fd(:), '.', 'DisplayName', legstr);
    fprintf('error in mode %d= %.3g\n', i, norm(dRdXi-dRdXi_fd,'fro'));
end

axis equal tight;
legend;

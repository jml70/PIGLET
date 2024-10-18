%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% unit test rdft2residual
% test evaluation of residual and gradient using rdft2residual

%% input parameters
P       = 7;    % number of Fourier modes in x1 direction
Q       = 5;    % number of Fourier modes in x2 direction
M       = (P*Q+1)/2;% number of independent Fourier modes
n_basis = 10;    % size of observables 
n_modes = 10;    % size of POD modes

rng(0);
%% build weights
rho         = 1 + rand(n_basis, n_basis, P,Q);
% rho_p       = xcorr(ones((P+1)/2,1));
% rho_q       = xcorr(ones(1,(Q+1)/2));
% rho         = sqrt(rho_p.*rho_q / (P*Q));

C       = zeros(n_basis, n_modes, P, Q);
for p = 1 : P
    for q = 1 : Q
        % weights at C=1 must be real
        % C must also be positive definite
        S       = randn(n_basis) + 1i*randn(n_basis);
        [Phi,D] = eig(S+S');
        Cfull   = Phi*abs(D)*Phi';
        C(:,:,p,q) = Cfull(:, 1:n_modes);
    end
end
[~,pqpairs] = idftmtx2(ones(P,Q));
% ensure C has required symmetry
C(:,:,pqpairs(:,2)) = conj(C(:,:,pqpairs(:,1)));
C(:,:,1) = real(C(:,:,1));

%% construct solution
% X 
X       = randn(n_modes, n_modes, M);
Y       = randn(n_basis, n_basis, P, Q);
for m = 1 : M
    % ensure diagonal is always positive
    Xpos    = X(:,:,m);
    Xdiag   = abs(diag(Xpos));
    Xpos    = Xpos - diag(diag(Xpos)) + diag(Xdiag);
    % ensure p=1 mode has real coefficients
    X_upper = triu(Xpos, 1);
    X_lower = tril(Xpos, 0);
    if m == 1
        X_upper = 0*X_upper;
    end
    Xpos    = X_lower + X_upper;
    L       = X_lower + 1i*X_upper.';
    % evaluate model
    pq      = pqpairs(m,1);
    CL      = C(:,:,pq)*L;
    CLLC    = CL*CL';
    Y(:,:,pqpairs(m,1))= CLLC;
    Y(:,:,pqpairs(m,2))= conj(CLLC);
    X(:,:,m)= Xpos;
end
F = ifft(ifft(Y,[],4), [], 3);
fprintf('|Im(F)| = %g\n', norm(imag(F(:))));
clear F;

% convert to cell array format
Yhalf = Y(:,:,:,1:(Q+1)/2);
Chalf = C(:,:,:,1:(Q+1)/2);

%% evaluate residual
tic;
[res0, grad0] = rdft2residual(X(:), Yhalf, Chalf, rho);
toc;
tic;
[res0, grad0] = rdft2residual(X(:), Yhalf, Chalf, rho);
toc;
fprintf('at X=X0\n');
fprintf('|R|        = %g\n', res0);
fprintf('|dR/dX|    = %g\n', norm(grad0));

%% evaluate gradient of residual
n_vars  = numel(X); % number of independent variables
gradFD  = zeros(n_vars,1);
step    = 1e-4*rms(X(:));

Y1      = rms(Y(:)) * (randn(size(Y)) + 1i*randn(size(Y)));%0*Y;
Y1      = Y1 + permute(conj(Y1), [2 1 3 4]);% ensure Hermitian Y
y1      = ifft(ifft(Y1,[],3),[],4,'symmetric');% ensure real inverse transform
Y1      = fft(fft(Y1,[],3),[],4);% ensure r

[res1,grad1] = rdft2residual(X(:), Y1, C, rho);

fprintf('evaluating gradient at Y=Y1\n');

for i = 1 : n_vars
    dX  = zeros(n_vars,1);
    dX(i)=step;
    res_plus = rdft2residual(X(:)+dX, Y1, C, rho);
    res_minus= rdft2residual(X(:)-dX, Y1, C, rho);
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

dRdX    = reshape(grad1, [n_modes n_modes M]);
dRdX_fd = reshape(gradFD,[n_modes n_modes M]);
for i = 1:M
    dRdXi =     (dRdX(:,:,i));
    dRdXi_fd=   (dRdX_fd(:,:,i));
    legstr=sprintf('M=%d',i-1);
    plot(dRdXi(:), dRdXi_fd(:), '.', 'DisplayName', legstr);
    fprintf('error in mode %d= %.3g\n', i, norm(dRdXi-dRdXi_fd,'fro'));
end

axis square tight;
legend;

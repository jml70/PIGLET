%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% unit test weightedCDCresidual
% test evaluation of residual and gradient using weightedCDCresidual

%% input parameters
P       = 11;    % number of Fourier modes in x1 direction
Q       = 13;    % number of Fourier modes in x2 direction
M       = (P*Q+1)/2;% number of independent Fourier modes
n_basis = 5;    % size of observables 
n_modes = 3;    % size of POD modes
symflag = 'symmetric';

rng(0);
%% build weights
rho         = randn(n_basis,n_basis,P,Q).^2;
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

%% ensure symmetry
[~,pqpairs]         = idftmtx2(ones(P,Q));
C(:,:,pqpairs(:,2)) = conj(C(:,:,pqpairs(:,1)));

%% construct solution
% ensure symmetry
X       = randn(n_modes, P, Q).^2;
[~,pqpairs]=idftmtx2(ones(P,Q));
X(:,pqpairs(:,2))=X(:,pqpairs(:,1));

Y       = pagemtimes(C.*shiftdim(X,-1), 'none', C, 'ctranspose');
F       = ifft(ifft(Y,[],4), [], 3);
fprintf('|Im(F)| = %g\n', norm(imag(F(:))));
clear F;


% convert to cell array format
Yary = shiftdim(mat2cell(Y, n_basis, n_basis, ones(1,P), ones(1,Q)), 2);
Cary = shiftdim(mat2cell(C, n_basis, n_modes, ones(1,P), ones(1,Q)), 2);

%% evaluate residual
tic;
[res0, grad0] = weightedCDCresidual(X(:), Y, C, rho, symflag);
toc;
tic;
[res0, grad0] = weightedCDCresidual(X(:), Y, C, rho, symflag);
toc;
fprintf('at X=X0\n');
fprintf('|R|        = %g\n', res0);
fprintf('|dR/dX|    = %g\n', norm(grad0));

%% evaluate gradient of residual
n_vars  = numel(X); % number of independent variables
gradFD  = zeros(n_vars,1);
step    = 1e-4*rms(X(:));

Y1      = rms(Y(:)) * (randn(size(Y)) + 1i*randn(size(Y)));%0*Y;
Y1ary   = shiftdim(mat2cell(Y1, n_basis, n_basis, ones(1,P), ones(1,Q)), 2);

[res1,grad1] = weightedCDCresidual(X(:), Y1, C, rho, symflag);

fprintf('evaluating gradient at Y=Y1\n');

for i = 1 : n_vars
    dX  = zeros(n_vars,1);
    dX(i)=step;
    res_plus = weightedCDCresidual(X(:)+dX, Y1, C, rho, symflag);
    res_minus= weightedCDCresidual(X(:)-dX, Y1, C, rho, symflag);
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

dRdX    = reshape(grad1, [n_modes P*Q]);
dRdX_fd = reshape(gradFD,[n_modes P*Q]);
for i = 1:P*Q
    dRdXi =     (dRdX(:,i));
    dRdXi_fd=   (dRdX_fd(:,i));
    legstr=sprintf('M=%d',i-1);
    plot(dRdXi(:), dRdXi_fd(:), '.', 'DisplayName', legstr);
    fprintf('error in mode %d= %.3g\n', i, norm(dRdXi-dRdXi_fd,'fro'));
end

axis square tight;
legend;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% test the objective function for fitting a transfer function

%% inputs
M       = 3;
P       = 5;
Q       = 7;
n_trials= 1000;
n_max_iter= 2e4;
pgtol   = 1e-7;

sigma   = [2.0 2.0];
domain  = [pi 2*pi];
n_param = M^2*P*Q;

%% define mask
mask_x2 = (1:P)' < P/2+1;
mask_x3 = (1:Q)  < Q/2+1;
mask    = mask_x2 .* mask_x3;

rho_phys= imfilter(mask, mask, 'circular', 'same');
rho_phys= ifftshift(rho_phys);

%% define autocorrelation function
R_four  = zeros(M,M,P,Q);
for pq = 1 : P*Q
    % Cholesky decomposition guarantees positive definite matrix
    L   = tril(randn(M,M)) + 1i*tril(randn(M,M), -1);
    R_four(:,:,pq) = L*L';
end
p_prime = [1 P:-1:2];
q_prime = [1 Q:-1:2];
R_four  = 1/2*(R_four + R_four(:,:,p_prime,q_prime));
% enforce real valued correlation
R_phys  = ifft(ifft(R_four,[],4),[],3,'symmetric');
R_four  = fft(fft(R_phys,[],4),[],3);


%% define cross-correlation function
% define transfer function
G_four  = (randn(M,M,P,Q) + 1i*randn(M,M,P,Q))*0.1 + eye(M);
G_four  = 1/2*(G_four + conj(G_four(:,:,p_prime,q_prime)));

C_four  = pagemtimes(R_four, G_four);
% enforce real valued 
C_phys  = ifft(ifft(C_four,[],4),[],3, 'symmetric');
C_four  = fft(fft(C_phys,[],4),[],3);
% weighted correlation
Y_phys  = C_phys .* shiftdim(rho_phys,-2);

%% measure residual and its gradient at minimum
G_flat      = G_four;
% encode
G_flat      = (G_flat + G_flat(:,:,p_prime,q_prime))/2 ...
          -1i*(G_flat - G_flat(:,:,p_prime,q_prime))/2;
G_flat      = real(G_flat(:));

[res0, grad0] = lsqtrans_residual(G_flat, R_four, Y_phys, rho_phys);
fprintf('at G = G0, Y = Y0, residual = %g\n', res0);

%% find gradient of objective away from this point
fprintf('evaluating gradient numerically:\n');
% add random perturbation 
noise       = 1e-1*randn(M,M,P,Q);
Y_phys1     = Y_phys + noise;
% 
[res1,grad1] = lsqtrans_residual(G_flat, R_four, Y_phys1, rho_phys);
fprintf('at G = G0, Y = Y1, residual = %g, expected %g\n', res1, norm(noise,'fro')^2);

grad1_fd    = zeros(n_param,1);
dG          = rms(G_flat) * 1e-3;
for i = 1 : n_param
    deltaG  = full(sparse(i,1,dG,n_param,1,1));
    res_fwd = lsqtrans_residual(G_flat + deltaG/2, R_four, Y_phys1, rho_phys);
    res_rev = lsqtrans_residual(G_flat - deltaG/2, R_four, Y_phys1, rho_phys);
    grad1_fd(i) = (res_fwd - res_rev) / dG;
end
fprintf('|grad|:    %g\n', norm(grad1,'fro'));
fprintf('|grad_fd|: %g\n', norm(grad1_fd,'fro'));
fprintf('|error|:   %g\n', norm(grad1_fd-grad1,'fro'));

%% test the solver
fprintf('testing numerical solution:\n');
G_solution  = lsqtrans(R_four, Y_phys, rho_phys, n_max_iter, pgtol);
G_error     = G_solution - G_four;

fprintf('|G|     = %g\n', norm(G_four,'fro'));
fprintf('|G_sol| = %g\n', norm(G_solution,'fro'));
fprintf('|error| = %g\n', norm(G_error,'fro'));

%% compare gradient
figure(1);
clf;
subplot(1,2,1);
plot(grad1, grad1_fd, '.');
title('Gradient at origin')
xlabel('Exact Gradient')
ylabel('Numerical Gradient')

subplot(1,2,2);
plot(real(G_four(:)), real(G_solution(:)), '.');
hold on;
plot(imag(G_four(:)), imag(G_solution(:)), '.');
title('Numerical vs. optimal solution')
xlabel('Optimal Coefficients')
ylabel('Numerical Solution')

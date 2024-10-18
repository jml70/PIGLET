%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% use a spectral density estimation method to recover two point correlation
% function
addpath([pwd '/../L-BFGS-B/Matlab']);
%% input parameters
N       = 33;       % number of grid points
L       = 4;        % domain size
n_p     = 1024;     % number of particles
n_iter  = 100;      % number of independent samples
sigma   = .4;

SNR_dB  = inf;
SNR     = 10^(SNR_dB/10);
b_solenoidal= true;     % enforce solenoidal condition
posdef  = true;        % algorithm for positive definite condition
excludeself=true;  % flag to exclude self contribution
Gamma   = 10*N;         % regularisation penalty

%% create parallel pool
pool    = gcp('nocreate');
if isempty(pool)
    pool= parpool('Threads');
end

%% define grid
% spatial coordinates
x1      = (0.5:N)/N * L - L/2;
x2      = x1;
[x1m,x2m]=ndgrid(x1, x2);
% wavenumber coordinates
kvec    = [0 : (N-1)/2, -(N-1)/2:-1] * 2*pi/L;
k1vec   = kvec;
k2vec   = kvec;

%% define kernel
ksize   = N;
X1      = x1m;% + L/N/2;
X2      = x2m;% + L/N/2;
G       = exp(-(X1.^2 + X2.^2)/sigma^2);
G_x     = -2/sigma^2*X2.*G;
G_y     = +2/sigma^2*X1.*G;

ww      = xcorr2(ones(N),ones(N)) / N^2;
G_xx    = xcorr2(G_x,G_x) ./ ww;
G_xy    = xcorr2(G_x,G_y) ./ ww;
G_yx    = xcorr2(G_y,G_x) ./ ww;
G_yy    = xcorr2(G_y,G_y) ./ ww;
ii      = (N-1)/2+1 : 2*N-1-(N-1)/2;

u_var   = G_yy(N,N);

Rij_analytical = {G_xx(ii,ii), G_xy(ii,ii); G_xy(ii,ii), G_yy(ii,ii)};
Rij_analytical = cell2mat(shiftdim(Rij_analytical,-2));

G_xx    = G_xx(ii,ii);
G_yy    = G_yy(ii,ii);
G_xy    = G_xy(ii,ii);
G_yx    = G_yx(ii,ii);

%% define spline basis 
tau     = linspace(-1/2, 1/2, N)*L;
order   = 3;
knots   = augknt(tau, order+1);
n_basis = length(knots) - order - 1;
n_modes = 2*n_basis;

%% allocate memory
% normal matrix
n_alpha     = n_basis^2;
nnz_expected= n_alpha * (order+1)^2;
BtB_sum     = spalloc(n_basis, n_basis, n_basis*(order+1));
CtC_sum     = spalloc(n_basis, n_basis, n_basis*(order+1));
CtUU_sum    = zeros(n_basis, 2);% basis for variance
uiuj_cospectrum_sum = zeros(n_basis, n_basis, N, 2, 2);
uiuj_cospectrum_ref = zeros(N,N,N,2,2);
RDF_x1x1x2_sum= zeros(n_basis, n_basis, N);
RDF_x2_sum  = zeros(N, 1);
rdf_x1x1_sum= zeros(n_basis, n_basis);

nPairsTotal = 0;

%% iteratively build 
for it = 1 : n_iter
    fprintf('iter=%d\n',it);
    %% define random incompressible field
    % gaussian white noise
    f       = randn(N+size(G,1)-1, N + size(G,2)-1);
    % convolve with curl operator
    ux      = convn(f, G_x, 'valid');
    uy      = convn(f, G_y, 'valid');

    %% evaluate two point correlation spectrally
    ux_hat  = fft(ux,[],2);
    uy_hat  = fft(uy,[],2);
    ui_hat  = cat(4, ux_hat, uy_hat);
    ui_hat  = reshape(ui_hat, [N 1 N 2 1]);
    uj_hat  = reshape(ui_hat, [1 N N 1 2]);
    uiuj_cospectrum_ref = uiuj_cospectrum_ref + conj(ui_hat).*uj_hat/n_iter/N;

    %% build random sample on grid
    x_interp    = rand(2,n_p) * L - L/2;
    x_interp    = diag([1 0.5]) * x_interp;
    %x_interp    = [x1m(:) x2m(:)].';
    % sort points ascending 
    [~,ord]     = sort(x_interp(1,:));
    x_interp    = x_interp(:,ord);
    % interpolate velocity field
    ux_interp   = interpn(x1, x2, ux, x_interp(1,:), x_interp(2,:), 'spline');
    uy_interp   = interpn(x1, x2, uy, x_interp(1,:), x_interp(2,:), 'spline');
    u_interp    = [ux_interp; uy_interp];
    % add measurement noise
    noise       = randn(size(u_interp)) * sqrt(1/SNR);
    u_interp    = u_interp + noise;

    %% evaluate spline basis functions
    % basis function at each of m knots
    [x1_unique,~,ic] = unique(x_interp(1,:));
    B0_m        = spcol(knots, order+1, x1_unique, 'sparse');
    B0_m        = B0_m(ic,:);
    %B0_m        = spcol(knots, order+1, x_interp(1,:), 'sparse');
    assert(size(B0_m,2) == n_basis, 'got wrong number of basis functions');

    %% evaluate nonuniform fourier transform
    % weight velocity by basis function
    weights     = ones(n_p,1);
    B0_u1       = full(u_interp(1,:).' .* B0_m);
    B0_u2       = full(u_interp(2,:).' .* B0_m);
    B0_w        = full(weights(:) .* B0_m);
    % evaluate fourier transform over x2 direction
    % 2 pi factor to account for normalised frequency
    u1_hat      = nufft(B0_u1, x_interp(2,:), kvec/(2*pi), 1);
    u2_hat      = nufft(B0_u2, x_interp(2,:), kvec/(2*pi), 1);
    ui_hat      = cat(3, u1_hat, u2_hat);
    B0_hat      = nufft(B0_w,    x_interp(2,:), kvec/(2*pi), 1);
    w_hat       = nufft(weights, x_interp(2,:), kvec/(2*pi), 1);

    %% evaluate RDF in x2 direction
    RDF_x2      = w_hat .* conj(w_hat);
    % exclude self contribution
    RDF_x2      = RDF_x2 - n_p*excludeself;
    nPairsAdded = n_p*(n_p-1*excludeself);
    RDF_x2_sum  = RDF_x2_sum + RDF_x2;
    nPairsTotal = nPairsTotal + nPairsAdded;
    
    %% evaluate Rij contribution for all particle pairs
    % normal matrix contribution for particle pairs
    BtB_sum     = BtB_sum + B0_m.' * B0_m * (n_p-1*excludeself);
    % contribution for variance
    CtC_sum     = CtC_sum   + B0_m.' * B0_m;
    CtUU_sum    = CtUU_sum  + B0_m.' * (u_interp.').^2;
    
    % obervation matrix contribution for particle pairs
    parfor p = 1 : n_p
        %% two-point particle density
        phase       = reshape(exp(-1i*k2vec*x_interp(2,p)), [1 1 N]);
        wp_dot_B0   = full(B0_m(p,:).') .* phase;   % n_basis x 1 x N
        wq_dot_B0   = permute(B0_hat, [3 2 1]);     % 1 x n_basis x N
        RDF_self    = B0_m(p,:).' * B0_m(p,:);      % self-interaction term
        RDF_x1x1x2_sum= RDF_x1x1x2_sum + (conj(wp_dot_B0) .* (wq_dot_B0) - RDF_self*excludeself);
        rdf_x1x1_sum= rdf_x1x1_sum + (B0_m(p,:).' * sum(B0_m,1) - RDF_self*excludeself);
        
        %% two-point velocity cospectrum function
        up_dot_B0   = full(B0_m(p,:).') .* phase .* reshape(u_interp(:,p), [1 1 1 2]); 
        % up_dot_B0 is n_basis x 1 x N x 2 x 1
        uq_dot_B0   = permute(ui_hat, [4 2 1 5 3]);
        % uq_dot_B0 is 1 x n_basis x N x 1 x 2   
        uiuj_self   = full(B0_m(p,:)' * B0_m(p,:)) .* shiftdim(u_interp(:,p) * u_interp(:,p)', -3);
        % uiuj_self is n_basis x n_basis x 1 x 2 x 2
        uiuj_cospectrum_sum = uiuj_cospectrum_sum + (conj(up_dot_B0) .* (uq_dot_B0) - uiuj_self*excludeself);
    end
   
    %% debug: plot vector field
    continue;
    figure(1);
    clf;
    [~, ux_x] = gradient(ux, x1, x2);
    [uy_y, ~] = gradient(uy, x1, x2);
    div_u       = ux_x + uy_y;
    S = pcolor(x1m, x2m, div_u);
    hold on;
    quiver(x1m, x2m, ux, uy, 'k');
    
    set(S,'edgecolor','none');
    cb=colorbar;
    axis equal tight xy;
end
Rij_ref=fftshift(ifft(uiuj_cospectrum_ref,[],3),3);

%% check symmetry error
symerror        = RDF_x1x1x2_sum - permute(conj(RDF_x1x1x2_sum), [2 1 3]);
fprintf('symmetry error in RDF: %g\n', norm(symerror(:)));
symerror        = uiuj_cospectrum_sum - permute(conj(uiuj_cospectrum_sum), [2 1 3 5 4]);
fprintf('symmetry error in cospectrum: %g\n', norm(symerror(:)));

%% define basis functions on x1 grid
% basis splines, evaluated at internal break points
B_tau           = spcol(knots, order+1, brk2knt(x1,2));%[tau(1) x1 tau(end)],2));
% zeroth derivative
B0_tau          = B_tau(1:2:end,:);
% first derivative
B1_tau          = B_tau(2:2:end,:); 
% invertible bassis
%B0_xtra         = spcol(knots, order+1, [tau(1) x1 tau(end)]);
x1xtra          = sort([tau, mean(tau([1 2])), mean(tau([end-1 end]))]);
%x1xtra          = linspace(tau(1), tau(end), n_basis+2);
B0_xtra         = spcol(knots, order+1, x1xtra);
B0_xtra2        = blkdiag(B0_xtra, B0_xtra);
%B0_xtra         = [B1_tau(1,:); B0_tau; B1_tau(end,:)];

%% solve for variance as function of x1 position
alpha_var       = CtC_sum \ CtUU_sum;
u_var_x1        = B0_xtra * alpha_var;

%% solve for RDF
% evaluate pair distribution function over x2 direction only
RDF_x2          = RDF_x2_sum/nPairsTotal;
rdf_x2          = ifft(RDF_x2);

% evaluate pair distribution function, conditioned upon x1, x1',x2
RDF_x1x1x2_alpha= zeros(n_basis, n_basis, N);
BtB_mean        = BtB_sum / sqrt(nPairsTotal);
BtB2            = blkdiag(BtB_mean, BtB_mean);
BtB_inverse     = inv(BtB_sum);
rdf_x1x1_alpha  = BtB_mean \ (rdf_x1x1_sum / BtB_mean);
[rdf_x1_alpha,S]= svds(rdf_x1x1_alpha,1);
rdf_x1_alpha    = sqrt(S) * rdf_x1_alpha;

for ik2 = 1 : N
    % solve B'B * R * B'B = Y
    Y           = RDF_x1x1x2_sum(:,:,ik2);
    % solve for positive definite Y
    %rdf_x1x1x2_alpha(:,:,n) = inv(BtB_mean) * Ypos * inv(BtB_mean);
    lamY    = sort(real(eig(Y)));
    RDF_x1x1x2_alpha(:,:,ik2) = BtB_mean \ (Y / BtB_mean);

    fprintf('p=%3d, |Y-Y''| = %8.3g, min(eig)=%10.3g, max(eig)=%10.3g, N(eig>0)=%d\n', ...
        ik2, norm(Y-Y','fro'), min(lamY), max(lamY), nnz(lamY>0));
end
rdf_x1x1x2_alpha= ifft(RDF_x1x1x2_alpha, [], 3);
fprintf('|Im(RDF)| = %g\n', norm(imag(rdf_x1x1x2_alpha(:))));
rdf_x1x1x2_alpha= real(rdf_x1x1x2_alpha);

%% set up linear constraints for solution
C_linear        = cell(1,1,N);
Q_linear        = cell(1,1,N);
W_linear        = cell(1,1,N);
for ik2 = 1 : N
    %% define linear constraints
    % solenoidal property ensures coefficients satisfy
    % alpha_ij (B_j'(x) + 1i*k2*B_j(x)) = 0
    P_solenoidal    = [B1_tau, -1i*k2vec(ik2)*B0_tau];
    Q_linear{ik2}   = null(P_solenoidal);
    C_linear{ik2}   = BtB2 * Q_linear{ik2};
    W_linear{ik2}   = B0_xtra2 * Q_linear{ik2};
end
C_linear        = cell2mat(C_linear);
Q_linear        = cell2mat(Q_linear);
W_linear        = cell2mat(W_linear);

%% fit spline coefficients to observations
% fourier transform to physical space
uiuj_covariance = ifft(uiuj_cospectrum_sum, [], 3, 'symmetric');

%{
% solve with linear constraint but no positive definite constraint
uiuj_covariance = uiuj_covariance ./ reshape(rdf_x2, [1 1 N]);
uiuj_cospectrum = fft(uiuj_covariance, [], 3);
Y               = permute(uiuj_cospectrum, [1 4 2 5 3]);
Y               = reshape(Y, [2*n_basis 2*n_basis N]);
J0              = lsqfft(Y, C_linear, rdf_x2, false);
uiuj_indefinite = pagemtimes(W_linear, pagemtimes(J0, 'none', W_linear, 'ctranspose'));
Rij_indefinite  = ifft(uiuj_indefinite, [], 3);
Rij0_indefinite = reshape(Rij_indefinite(:,:,1), [n_basis 2 n_basis 2]);
Rij0_indefinite = permute(Rij0_indefinite, [1 3 2 4]);
% now search for positive definite solution nearest non-definite solution
% subject to weighting by rdf_x2
rho             = rdf_x2; % weighting
rho(1)          = Gamma*rho(1); % regularisation penalty at x=0
J               = lsqfft(uiuj_indefinite, W_linear, rho, true);
%}

% solve for spline coefficients of weighted correlation function
BtB_full        = full(BtB_mean);
uiuj_rdf_alpha  = pagemldivide(BtB_full, pagemrdivide(uiuj_covariance, BtB_full'));
% evaluate weighted solution on grid, then correct for variance
uiuj_rdf        = pagemtimes(B0_xtra, pagemtimes(uiuj_rdf_alpha, B0_xtra'));
rdf             = pagemtimes(B0_xtra, pagemtimes(rdf_x1x1x2_alpha, B0_xtra'));
rdf             = tensorprod(B0_xtra, rdf, 2, 2);
% correct for pair density
uiuj_indefinite = uiuj_rdf ./ rdf;%reshape(rdf_x2, [1 1 N]); 
Rij0_indefinite = squeeze(uiuj_indefinite(:,:,1,:,:));
% fourier transform to get cospectrum on regular grid (x1,x2)
uiuj_cospectrum = fft(uiuj_indefinite, [], 3);
% reshape objective (n_basis,2,n_basis,2,N)
Y               = permute(uiuj_cospectrum, [1 4 2 5 3]);
Y               = reshape(Y, [2*n_basis 2*n_basis N]);
% solve in least squares sense with linear constraints and positive definite constraint 
% solution will be closest to original unconstrained solution uiuj_covariance
rho             = rdf_x2.^4; % weighting
rho(1)          = 1*rho(1); % regularisation penalty at x=0
J               = lsqidft(Y, W_linear, rho, true);

%{
% correct for pair density
uiuj_covariance  = uiuj_covariance ./ reshape(rdf_x2, [1 1 N]);
uiuj_cospectrum_corr = fft(uiuj_covariance, [], 3);
% conver to (n_basis,2,n_basis,2,N) ordering
Y               = permute(uiuj_cospectrum_corr, [1 4 2 5 3]);
Y               = reshape(Y, [n_basis*2, n_basis*2, N]);
% solve constrained optimisation problem
rho             = rdf_x2; % weighting
rho(1)          = Gamma*rho(1); % regularisation penalty at x=0
J               = lsqfft(Y, C_linear, rho, true);
%}

% expand constrained solution to full basis
% H = Q*J*Q'
uiuj_cospectrum_alpha = pagemtimes(Q_linear, pagemtimes(J, 'none', Q_linear, 'ctranspose'));
uiuj_cospectrum_alpha = reshape(uiuj_cospectrum_alpha, [n_basis 2 n_basis 2 N]);
uiuj_cospectrum_alpha = permute(uiuj_cospectrum_alpha, [1 3 5 2 4]);

%% inverse transform
% inverse transform to get two point velocity correlation
Rij_alpha       = ifft(uiuj_cospectrum_alpha, [], 3, 'symmetric');
fprintf('|Im(Rij)|= %g\n', norm(imag(Rij_alpha(:))));
Rij_alpha       = real(Rij_alpha);

%% fftshift all quantities
rdf_x2          = fftshift(rdf_x2);
rdf_x1x1x2_alpha= fftshift(rdf_x1x1x2_alpha, 3);
Rij_alpha       = fftshift(Rij_alpha, 3);
j0              = (N-1)/2+1;

%% evaluate RDF on regular grid
B_grid          = spcol(knots, order+1, brk2knt(x1,2));
B0_grid         = B_grid(1:2:end,:);
B1_grid         = B_grid(2:2:end,:);
%B0_grid         = spcol(knots, order+1, x1);
rdf_grid        = tensorprod(B0_grid, rdf_x1x1x2_alpha, 2, 2);
rdf_grid        = tensorprod(B0_grid, rdf_grid , 2, 2);
rdf_grid        = real(rdf_grid);
rdf_x1x1_grid   = B0_grid * rdf_x1x1_alpha * B0_grid';
rdf_x1          = B0_grid * rdf_x1_alpha;


%% evaluate Rij on regular grid
Rij_grid        = tensorprod(B0_grid, Rij_alpha, 2, 2);
Rij_grid        = tensorprod(B0_grid, Rij_grid , 2, 2);
Rij_grid        = real(Rij_grid);

Rij_0_xtra      = tensorprod(B0_xtra, Rij_alpha(:,:,j0,:,:), 2, 2);
Rij_0_xtra      = squeeze(tensorprod(B0_xtra, Rij_0_xtra, 2, 2));

% correct for pair density
%Rij_grid        = Rij_grid ./ reshape(N*rdf_x2,[1 1 N]);
%Rij_grid        = Rij_grid ./ (N*rdf_grid);%
%Rij_grid        = Rij_grid ./ rdf_x1x1_grid;
%Rij_grid        = Rij_grid ./ rdf_grid;

uiuj_covar      = zeros(N, 2, 2);
uiuj_covar_ref  = zeros(N, 2, 2);
for ix1 = 1 : N
    uiuj_covar(ix1,:,:) = shiftdim(Rij_grid(ix1,ix1,j0,:,:), 2);
    uiuj_covar_ref(ix1,:,:)= shiftdim(Rij_ref(ix1,ix1,j0,:,:), 2);
end

%% check positive definite condition for modes evaluated on grid
uiuj_grid       =  fft(ifftshift(Rij_grid,3), [], 3);

for ik2 = 1 : N
    uiuj = permute(uiuj_grid(:,:,ik2,:,:), [1 4 2 5 3]);
    uiuj = reshape(uiuj, [1 1]*sqrt(numel(uiuj)));
    
    eigU=real(eig(uiuj));
    fprintf('p = %3d, min(eigU) = %10.4g, max(eigU) = %10.4g, N(eigU>0)= %3d / %3d\n', ik2, min(eigU), max(eigU), nnz(eigU>0), numel(eigU));
end

%% plot pair distribution function
figure(1);
clf;
% probability distribution in x1 direction
subplot(2,2,1);
plot(x1, rdf_x1, 'k.-');
pbaspect([4/3 1 1]);
xlabel('$x_1$','FontSize',20,'Interpreter','latex');
ylabel('$P_{1}(x_1)$','FontSize',20,'Interpreter','latex');
set(gca,'ticklabelinterpreter','latex','fontsize',20);
%ylim([0 1/L])

% probability distribution in x2 direction
subplot(2,2,2);
hold on;
for ix1 = 1 : N
    for ix1p = 1 : N
        plot(x2, squeeze(rdf_grid(ix1p, ix1,:)), '.-');
    end
end
plot(x2, rdf_x2, 'k-', 'linewidth', 2);
pbaspect([4/3 1 1]);
xlabel('$x_2$','FontSize',20,'Interpreter','latex');
ylabel('$P_{2}(x_2-x_2'')$','FontSize',20,'Interpreter','latex');
set(gca,'ticklabelinterpreter','latex','fontsize',20);
% joint probability in x1 direction
subplot(2,2,3);
imagesc(x1, x1, rdf_grid(:,:,x2==0)');
axis equal tight xy;
cb=colorbar;
xlabel('$x_1''$','FontSize',20,'Interpreter','latex');
ylabel('$x_1$','FontSize',20,'Interpreter','latex');
set(gca,'fontsize',20,'ticklabelinterpreter','latex');
title('$P_{112}(x_1'',x_1, 0)$','FontSize',20,'Interpreter','latex');

% joint probabiltiy in x1, x1', conditional upon x2
subplot(2,2,4);
imagesc(x1, x1, rdf_x1x1_grid');
axis equal tight xy;
cb=colorbar;
xlabel('$x_1''$','FontSize',20,'Interpreter','latex');
ylabel('$x_1$','FontSize',20,'Interpreter','latex');
set(gca,'fontsize',20,'ticklabelinterpreter','latex');
title('$P_{11}(x_1'',x_1)$','FontSize',20,'Interpreter','latex');

%% compare magnitude of variance
figure(5);
clf;
marker={'o-','<-';'s-','>-'};
% variance imposed by regularisation constraint
hold on;
plot(x1xtra, diag(Rij0_indefinite(:,:,1,1))/u_var, 'rx-', 'DisplayName', '$\langle R_{11}(x_1,x_1,0) \rangle$ target');
plot(x1xtra, diag(Rij0_indefinite(:,:,2,2))/u_var, 'bx-', 'DisplayName', '$\langle R_{22}(x_1,x_1,0) \rangle$ target');
plot(x1xtra, diag(Rij0_indefinite(:,:,2,1))/u_var, 'kx-', 'DisplayName', '$\langle R_{12}(x_1,x_1,0) \rangle$ target');
% variance imposed by Lagrange multiplier constraint
%plot(x1xtra, u_var_x1(:,1)/u_var, 'rx-', 'DisplayName', '$\langle u_1(x_1)^2 \rangle$');
%hold on;
%plot(x1xtra, u_var_x1(:,2)/u_var, 'bx-', 'DisplayName', '$\langle u_2(x_1)^2 \rangle$');
% covariance at x1=x1', x2=0
plot(x1xtra, diag(Rij_0_xtra(:,:,1,1))/u_var, 'ro-', 'DisplayName', '$\langle R_{11}(x_1,x_1,0) \rangle$');
plot(x1xtra, diag(Rij_0_xtra(:,:,2,2))/u_var, 'bo-', 'DisplayName', '$\langle R_{22}(x_1,x_1,0) \rangle$');
plot(x1xtra, diag(Rij_0_xtra(:,:,1,2))/u_var, 'ko-', 'DisplayName', '$\langle R_{12}(x_1,x_1,0) \rangle$');

%plot(x1, uiuj_covar(:,1,1)/u_var, 'ro-', 'DisplayName', '$\langle R_{11}(x_1,x_1,0) \rangle$');
%lot(x1, uiuj_covar(:,2,2)/u_var, 'bo-', 'DisplayName', '$\langle R_{22}(x_1,x_1,0) \rangle$');
%plot(x1, uiuj_covar(:,1,2)/u_var, 'ko-', 'DisplayName', '$\langle R_{12}(x_1,x_1,0) \rangle$');

% reference covariance 
plot(x1, uiuj_covar_ref(:,1,1)/u_var, 'rs--', 'DisplayName', '$\langle R_{11}(x_1,x_1,0) \rangle$ REF');
plot(x1, uiuj_covar_ref(:,2,2)/u_var, 'bs--', 'DisplayName', '$\langle R_{22}(x_1,x_1,0) \rangle$ REF');
plot(x1, uiuj_covar_ref(:,1,2)/u_var, 'ks--', 'DisplayName', '$\langle R_{12}(x_1,x_1,0) \rangle$ REF');

plot(x1([1 end]), [1 1], 'k-', 'linewidth', 2);
ylim([-0.2 1.4]);
xlabel('$x_1$','interpreter','latex','fontsize',20);
ylabel('$u_i u_j/\sigma^2$','interpreter','latex','fontsize',20);
set(gca,'ticklabelinterpreter','latex','fontsize',20);
set(legend,'interpreter','latex','fontsize',20,'location','south');
pbaspect([4/3 1 1]);

%% draw velocity correlation in x1,x1' plane
figure(2);
clf;
tiledlayout(2,4);
for i = 1 : 2
    for j = 1 : 2
        % reconstructed
        nexttile;
        imagesc(x1, x1, Rij_grid(:,:,j0,i,j)');
        axis equal tight xy;
        colorbar;
        colormap(jet);
        xlabel('$x_1''$','interpreter','latex','fontsize',20);
        ylabel('$x_1$','interpreter','latex','fontsize',20);
        titstr = sprintf('$R_{%d%d}(x_1'',x_1,0)$',i,j);
        title(titstr,'FontSize',20,'Interpreter','latex');
        caxis([-1 1]*u_var);

        % residual from reference
        nexttile;
        Rij_err =  Rij_grid(:,:,j0,i,j) - Rij_ref(:,:,j0,i,j);
        imagesc(x1, x1, Rij_err');
        axis equal tight xy;
        hold on;
        colorbar;
        colormap(jet);
        titstr = sprintf('$\\Delta R_{%d%d}(x_1'' x_1, 0)$',i,j);
        title(titstr,'FontSize',20,'Interpreter','latex')
        xlabel('$x_1''$','interpreter','latex','fontsize',20);
        ylabel('$x_1$','interpreter','latex','fontsize',20);
        caxis([-1 1]*u_var*.1);
    end
end

%% draw velocity correlation in x1,x2 plane
figure(3);
clf;
ix1p=17;
tiledlayout(2,4);

for i = 1 : 2
    for j = 1 : 2
        % empirical solution
        nexttile;
        imagesc(x1, x2, squeeze(Rij_grid(ix1p,:,:,i,j))');
        axis equal tight xy;
        hold on;
        plot(x1(ix1p),0,'ko');
        colorbar;
        colormap(jet);
        titstr = sprintf('$R_{%d%d}(%.1f, x_1, x_2)$',i,j,x1(ix1p));
        title(titstr,'FontSize',20,'Interpreter','latex')
        xlabel('$x_1$','interpreter','latex','fontsize',20);
        ylabel('$x_2$','interpreter','latex','fontsize',20);
        caxis([-1 1]*u_var);

        % analytical solution
        nexttile;
        Rij_err =  squeeze(Rij_grid(ix1p,:,:,i,j)) - squeeze(Rij_ref(ix1p,:,:,i,j));
        imagesc(x1, x2, Rij_err');
        axis equal tight xy;
        hold on;
        plot(x1(ix1p),0,'ko');
        colorbar;
        colormap(jet);
        titstr = sprintf('$\\Delta R_{%d%d}(%.1f, x_1, x_2)$',i,j,x1(ix1p));
        title(titstr,'FontSize',20,'Interpreter','latex')
        xlabel('$x_1$','interpreter','latex','fontsize',20);
        ylabel('$x_2$','interpreter','latex','fontsize',20);
        caxis([-1 1]*u_var);
    end
end
drawnow;

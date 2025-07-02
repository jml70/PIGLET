%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% test building a discrete fourier transform feature representation of the
% isotropic Gaussian process model

%% input
%src_dir             = 'L:\turtle\p512\downsample2x\noise1\';
src_dir             = 'L:\DAChallenge\DA_CASE01\DA_CASE01_TR\DA_CASE01_TR_ppp_0_050';
correl_pat          = '%s/GPModel.mat';
font_size           = 20;
n_pts               = 100; % number of points for testing model

%% start threads parallel pool
pool            = gcp('nocreate');
if isempty(pool)
    pool        = parpool('Threads');
end

%% load
correl_file         = sprintf(correl_pat, src_dir);
fprintf('loading %s\n', correl_file);
fs                  = load(correl_file);
flow                = fs.flow;
%flow=turtle_parameters('L:\turtle\p512\p512.h5');
%flow.u_tau=flow.u_prime;

eta_ref             = flow.eta;
epsilon_ref         = flow.epsilon;
tau_eta_ref         = sqrt(flow.nu/flow.epsilon);
nu                  = flow.nu;
correlation         = fs.correlation;
rvec                = correlation.rvec;
box_size            = rvec(end)/sqrt(3);
kappa               = correlation.kappa;
fprintf('done\n');

%% fit structure functions using histogram
rvec                = correlation.rvec;
DLL_cond_r          = correlation.DLL_sum ./ correlation.r_hist;
DNN_cond_r          = correlation.DNN_sum ./ correlation.r_hist;
SLL_cond_r          = correlation.SLL_sum ./ correlation.r_hist;
SNN_cond_r          = correlation.SNN_sum ./ correlation.r_hist;

RLL_cond_r          = correlation.u_var - DLL_cond_r/2;
RNN_cond_r          = correlation.u_var - DNN_cond_r/2;

%% build DFT
[Rij_grid,E3D,k3D]  = correlation.buildDFT();
Rij_ref             = correlation.covarianceTensor([0;0;0], [1;0;0]*correlation.rvec, 'Approximate', false);
Rij_ref             = squeeze(Rij_ref);
domain              = correlation.domain;
% permute to useful order for plotting
Rij_grid            = permute(Rij_grid, [3 4 5 1 2]);
Rij_ref             = permute(Rij_ref, [3 1 2]);
RLL_ref             = Rij_ref(:,1,1);
RNN_ref             = Rij_ref(:,2,2);

x1grid              = correlation.x1vec;
x2grid              = correlation.x2vec;
x3grid              = correlation.x3vec;
E11_grid            = fft(Rij_grid(:,1));
n_grid              = length(x1grid);

%% differentiate R11 spectrally
d2R11_r0_ref        = correlation.correlation(0, 2, 1, 1);
epsilon_r0          = -15*nu*d2R11_r0_ref;

R11_ft              = fft(Rij_grid(:,1,1,1,1));
dx1                 = mean(diff(correlation.x1vec));
d2R11               = ifft(-correlation.k1vec(:).^2 .* R11_ft, 'symmetric');
epsilon_DFT         = -15*nu*d2R11(1);
d2R11_fd            = 4*del2(Rij_grid(:,1), dx1);

%% report
fprintf('------------------------------------------------------------------\n');
fprintf('TKE from:\n');
fprintf('   RLL      : %6.2f u_tau^2\n', RLL_ref(1)/flow.u_tau^2);
fprintf('   DFT      : %6.2f u_tau^2\n', Rij_grid(1)/flow.u_tau^2);
fprintf('dissipation rate from:\n');
fprintf('   reference: %6.2e W/kg\n', flow.epsilon);
fprintf('   RLL      : %6.2e W/kg\n', epsilon_r0);
fprintf('   DFT      : %6.2e W/kg\n', epsilon_DFT);
fprintf('there are %d wavenumbers with <=0 energy\n', nnz(E3D==0));

%% compare covariance tensor from two models
fprintf('------------------------------------------------------------------\n');
x_query             = diag(domain/2) * rand(3,n_pts);
fprintf('evaluating covariance with %d points\n', n_pts);
tic;
K_ref               = correlation.covarianceTensor(x_query, x_query, 1, 1, 'Approximate', false);
fprintf('exact took %0.3f s\n', toc);
tic;
K_dft               = correlation.covarianceTensorDFT(x_query, x_query);
fprintf('DFT took %0.3f s\n', toc);

K_dft               = reshape(permute(K_dft,[2 1 4 3]), [3*n_pts, 3*n_pts]);
K_ref               = reshape(permute(K_ref,[2 1 4 3]), [3*n_pts, 3*n_pts]);
K_dft_hat           = K_ref \ K_dft;
lambda              = eig(K_dft_hat);

fprintf('|Kref-Kdft|=%g\n', norm(K_dft-K_ref,'fro'));
fprintf('|Kref|=%g\n',norm(K_ref,'fro'));
fprintf('|Kdft|=%g\n',norm(K_dft,'fro'));
fprintf('eig(K_ref\\K_dft) = %.3f to %.3f\n', min(lambda), max(lambda));

%% test covariance inner product with DFT
fprintf('------------------------------------------------------------------\n');
fprintf('testing definition of DFT inner product:\n')
u_random            = randn(3, n_pts);
K_dot_u_ref         = K_dft * reshape(u_random', [3*n_pts 1]);
K_dot_u_ref         = reshape(K_dot_u_ref, [n_pts 3])';
K_dot_u             = correlation.covarianceInnerProductDFT(x_query, x_query, u_random);
K_dot_u_error       = K_dot_u - K_dot_u_ref;

fprintf('|error|           = %g\n', norm(K_dot_u_error,'fro'));
fprintf('|Kdft * u| direct = %g\n', norm(K_dot_u_ref,'fro'));
fprintf('|Kdft * u| nufft  = %g\n', norm(K_dot_u,'fro'));

%% generate a random realisation
fprintf('------------------------------------------------------------------\n');
fprintf('generating a random realisation of the flow field...\n')
n_k                 = correlation.n_DFT;
weights             = randn(3,1,n_k,n_k,n_k);
% apply symmetry of complex conjugate pairs
ik1p                = [1 n_k:-1:2];% index of complex conjugate pair
ik2p                = ik1p;
ik3p                = ik1p;
weights             = 1/2*(weights + weights(:,1,ik1p,ik2p,ik3p)) ...
                    +1i/2*(weights - weights(:,1,ik1p,ik2p,ik3p));
% check sqrt calculated correctly
Eij_four            = pagemtimes(correlation.Eij_sqrt, correlation.Eij_sqrt);
fprintf('error in sqrt(W): %g\n', norm(Eij_four-correlation.Eij_four,'fro'));
% 
weights             = pagemtimes(correlation.Eij_sqrt, weights);
% inverse transform
u_sample            = ifft(ifft(ifft(weights,[],5),[],4),[],3,'symmetric');
u_sample            = permute(u_sample, [3 4 5 1 2]);
u_sample_var        = mean(u_sample.^2,1:3);
% sample autocorrelation
Ruu_sample          = ifft(mean(abs(fft(u_sample,[],1)).^2,[2 3]),[],1)/n_k;
Ruu_sample          = squeeze(Ruu_sample);

fprintf('sample variance: %6.3e %6.3e %6.3e\n', u_sample_var);
fprintf('<u^2> ref:       %6.3e\n', RLL_ref(1));

%% compare to signal sampled using nufft
dsfactor            = 1;
x1test              = correlation.x1vec(1:dsfactor:end);
x2test              = correlation.x2vec(1:dsfactor:end);
x3test              = correlation.x3vec(1:dsfactor:end);
n_x_test            = length(x1test);
[x1t,x2t,x3t]       = ndgrid(x1test, x2test, x3test);
weights             = squeeze(weights);
tic;
u_sample_nufft      = correlation.evaluateWeightsAt(weights, [x1t(:) x2t(:) x3t(:)]');
u_sample_nufft      = reshape(u_sample_nufft, [3 n_x_test n_x_test n_x_test]);
u_sample_nufft      = permute(u_sample_nufft, [2 3 4 1]);
fprintf('took %0.3f s to interpolate %d points\n', toc, numel(x1t));
%
u_sample_fft        = u_sample(1:dsfactor:end,1:dsfactor:end,1:dsfactor:end,:);
fprintf('discrepancy is %g\n', norm(u_sample_fft-u_sample_nufft,'fro'));

%% show model covariance matrices
figure(10);
clf;
tiledlayout(1,3);
nexttile;
imagesc(K_dft);
axis equal tight ij;
colorbar;
title('$K_{dft}$','interpreter','latex','fontsize',font_size);

nexttile;
imagesc(K_ref);
axis equal tight ij;
colorbar;
title('$K_{ref}$','interpreter','latex','fontsize',font_size);

nexttile;
imagesc(K_ref\K_dft);
axis equal tight ij;
colorbar;
title('$K_{ref}^{-1}K_{dft}$','interpreter','latex','fontsize',font_size);

%% show realisation of flow field
figure(2);
clf;
imagesc(correlation.x1vec, correlation.x2vec, u_sample(:,:,1,1)');
axis equal tight xy;

%% compare dft
figure(1);
clf;
uvar=RLL_ref(1);
plot(correlation.rvec, RLL_ref/uvar, 'r-', 'DisplayName', '$R_{LL}$ Ref.');
hold on;
plot(correlation.rvec, RLL_cond_r/uvar, 'r.', 'DisplayName', '$R_{LL}$ Hist.');
plot(correlation.rvec, RNN_ref/uvar, 'b-', 'DisplayName', '$R_{NN}$ Ref.');
plot(correlation.rvec, RNN_cond_r/uvar, 'b.', 'DisplayName', '$R_{NN}$ Hist.');

% longitudinal
plot(correlation.x1vec, Rij_grid(:,1,1,1,1)/uvar, 'r+', 'DisplayName', '$R_{11}$');
% transverse
plot(correlation.x1vec, Rij_grid(:,1,1,2,2)/uvar, 'bx', 'DisplayName', '$R_{22}$');
plot(correlation.x1vec, Rij_grid(:,1,1,3,3)/uvar, 'b+', 'DisplayName', '$R_{22}$');
% cross
plot(correlation.x1vec, Rij_grid(:,1,1,1,2)/uvar, 'k.', 'DisplayName', '$R_{12}$');
plot(correlation.x1vec, Rij_grid(:,1,1,1,3)/uvar, 'g.', 'DisplayName', '$R_{13}$');
plot(correlation.x1vec, Rij_grid(:,1,1,2,3)/uvar, 'm.', 'DisplayName', '$R_{23}$');

% autocorrelation of sample
%plot(correlation.x1vec, Ruu_sample(:,1), 'ro');

set(gca,'fontsize',font_size,'ticklabelinterpreter','latex');                       
xlabel('$x$','interpreter','latex','fontsize',font_size);
ylabel('$R_{ij}(x\mathbf{e}_1)$','interpreter','latex','fontsize',font_size);

%% compare autocorrelation function
figure(2);
clf;
imagesc(x1grid, x2grid, Rij_grid(:,:,1,1,1)');
axis equal tight xy;

%% plot 3D spectrum
figure(3);
clf;
loglog(k3D, E3D, 'ko', 'DisplayName', '$E(\kappa)$ 3D Spectrum');
hold on
loglog(k3D, 1.5*epsilon_ref^(2/3)* k3D.^(-5/3), 'k--', 'DisplayName', '$C\epsilon^{2/3}\kappa^{-5/3}$ K41 Scaling');

loglog(correlation.k1vec, real(E11_grid)/n_grid, 'kx-');

pbaspect([4/3 1 1]);
xlabel('$\kappa$','interpreter','latex','fontsize',font_size);
ylabel('$E(\kappa)$','interpreter','latex','fontsize',font_size);
set(gca,'fontsize',font_size,'ticklabelinterpreter','latex');                       
xlim([0 correlation.kappa(end)])
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% fit isotropic gaussian process model to histogram data
addpath(genpath([fileparts(mfilename('fullpath')) '/core']));

%% input parameters
src_dir             = 'L:\DAChallenge\DA_CASE01_12092025\DA_CASE01_TR\models';
correl_pat          = '%s/IsotropicGP.mat';
r_cut               = 0.2;% cutoff length-scale for fit
initial_guess       = 'uniform'; % uniform, lsq or zero
algorithm           = 'active-set';%'trust-region-reflective'; % trust-region-reflective, interior-point, 'active-set';
font_size           = 24;
n_kappa             = 128;

%% load
correl_file         = sprintf(correl_pat, src_dir);
fprintf('loading %s\n', correl_file);
fs                  = load(correl_file);
flow                = fs.flow;
eta_ref             = flow.eta;
epsilon_ref         = flow.epsilon;
tau_eta_ref         = sqrt(flow.nu/flow.epsilon);
nu                  = flow.nu;
gpmodel             = fs.gpmodel;
rvec                = gpmodel.rvec;
box_size            = rvec(end)/sqrt(3);
kappa               = gpmodel.kappa;
fprintf('done\n');

%% override wavenumber axis?
warning('override wavenumber axis')
kvec                = (1:n_kappa) * 2*pi/(2*flow.h);
gpmodel.kappa       = kvec;
gpmodel.n_kappa     = length(kvec);

%% fit using log likelihood model
fprintf('fitting maximum likelihood estimate\n')
%gpmodel.fit(r_cut, 'InitialGuess', initial_guess, ...
%    'Algorithm', algorithm);
% set acceleration noise variance
posErrorVariance    = gpmodel.noiseVariance / sum(flow.Vstencil.^2);
gpmodel.accNoiseVariance = sum(flow.Astencil.^2) * posErrorVariance;

%% fit structure functions using histogram
rvec                = gpmodel.rvec;
DLL_cond_r          = gpmodel.DLL_sum ./ gpmodel.r_hist;
DNN_cond_r          = gpmodel.DNN_sum ./ gpmodel.r_hist;
SLL_cond_r          = gpmodel.SLL_sum ./ gpmodel.r_hist;
SNN_cond_r          = gpmodel.SNN_sum ./ gpmodel.r_hist;

RLL_cond_r          = gpmodel.u_var - DLL_cond_r/2;
RNN_cond_r          = gpmodel.u_var - DNN_cond_r/2;

%% evaluate gpmodel functions
% typical velocity 
u_prime             = sqrt(gpmodel.u_var);
lag0                = find(gpmodel.lags==0);

% velocity-velocity gpmodel
[RLL, RNN]          = gpmodel.correlation(gpmodel.rvec);
[RLL0, RNN0]        = gpmodel.correlation(0);
DLL                 = 2*(RLL0 - RLL);
DNN                 = 2*(RNN0 - RNN);
SLL                 = 2*(RLL0 + RLL);
SNN                 = 2*(RNN0 + RNN);

E3D                 = gpmodel.energySpectralDensity(kappa);

%% evaluate dissipation from fit
% evaluate mean square gradient from gpmodel function
[dRLL2_0,dRNN2_0]   = gpmodel.correlation(0, 'Derivative', 2);
du1dx1_sq           = -dRLL2_0(gpmodel.lags==0);
epsilon             = 15*nu*du1dx1_sq;
tau_eta             = sqrt(nu/epsilon);

%% report measurement noise
fprintf('<u^2> (direct): %g\n', gpmodel.u_var);
fprintf('u''/U_bulk     : %g\n', sqrt(gpmodel.u_var)/flow.U_bulk);
fprintf('u''/u_tau      : %g\n', sqrt(gpmodel.u_var)/flow.u_tau);
fprintf('RLL(0)        : %g\n', RLL0);
fprintf('noise         : %g\n', gpmodel.noiseVariance);
fprintf('sigma/U_b     : %g\n', sqrt(gpmodel.noiseVariance)/flow.U_bulk);
fprintf('sigma/u_tau   : %g\n', sqrt(gpmodel.noiseVariance)/flow.u_tau);
fprintf('position error: %g m (~%g px)\n', sqrt(posErrorVariance), sqrt(posErrorVariance)/.1*1024);
fprintf('SNR           : %0.1f dB\n', -10*log10(gpmodel.noiseVariance/gpmodel.u_var));
fprintf('epsilon       : %g W/kg\n', epsilon);
fprintf('epsilon_ref   : %g W/kg\n', epsilon_ref);
fprintf('tau_eta       : %g s\n', tau_eta);
fprintf('tau_eta_ref   : %g s\n', tau_eta_ref);
fprintf('kmax eta      : %g \n', max(kappa)*eta_ref);

%% save
fs.gpmodel      = gpmodel;
fprintf('saving to %s\n', correl_file);
%save(correl_file, '-v7.3', '-struct', 'fs');
warning('NOT SAVED')

%% plot the energy spectrum
figure(2);
clf;
loglog(kappa * eta_ref, E3D, 'kx', 'DisplayName', 'ML Fit')
hold on;
loglog(kappa * eta_ref, 1.2*kappa.^(-5/3)*epsilon_ref^(2/3), 'k--', 'DisplayName', '$\kappa^{-5/3}$')
xlabel('$\kappa \eta$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$E_{11}$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'fontsize',font_size,'ticklabelinterpreter','latex');
axis tight;
pbaspect([4/3 1 1]);
%ylim([1e-6 1e-3]);

%% plot the gpmodel functions
figure(1);
clf;
plot(rvec/eta_ref, RLL / RLL(1), 'r-', 'DisplayName', '$R_{LL}$ Fit', 'LineWidth', 2);
hold on;
plot(rvec/eta_ref, RLL_cond_r/ RLL(1), 'r.', 'DisplayName', '$R_{LL}$ Hist.');

plot(rvec/eta_ref, RNN / RNN(1), 'b-', 'DisplayName', '$R_{NN}$', 'LineWidth', 2);
plot(rvec/eta_ref, RNN_cond_r/ RNN(1), 'b.', 'DisplayName', '$R_{NN}$ Hist.');

plot([1 1]*r_cut/eta_ref, [-1 1]*2, 'k--', 'HandleVisibility', 'off')

pbaspect([4/3 1 1]);
ylim([-0.2 1.1]);
xlim([0 rvec(end)/eta_ref]);
xlabel('$r/\eta$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$R_{LL}/{u''}^2, R_{NN}/{u''}^2$', 'interpreter', 'latex', 'fontsize', font_size);
set(legend,'interpreter','latex','fontsize',font_size,'location','northeast','numcolumns',2);
set(gca,'fontsize',font_size,'TickLabelInterpreter','latex');
hold on;
%set(gca,'xscale','log')

exportgraphics(gcf, 'figures/case1_isotropic_correlation.png', 'ContentType', 'Image');

return;

%% plot structure functions functions
figure(3);
clf;
set(gcf,'color','w');

layout=tiledlayout(1,2);

% longitudinal and transverse structure function
nexttile;
plot(rvec/eta_ref, DLL_cond_r / u_prime^2, 'r.', 'DisplayName', '$D_{LL}$ hist');
hold on;
plot(rvec/eta_ref, DNN_cond_r / u_prime^2, 'b.', 'DisplayName', '$D_{LL}$ hist');
plot(rvec/eta_ref, DLL / u_prime^2, 'k-', 'DisplayName', '$D_{NN}$ MLE', 'LineWidth', 1.5);
plot(rvec/eta_ref, DNN / u_prime^2, 'k--', 'DisplayName', '$D_{NN}$ MLE', 'LineWidth', 1.5);
plot([1 1]*box_size/eta_ref, [0 5], 'k--', 'HandleVisibility', 'off')

pbaspect([4/3 1 1]);
xlabel('$r/\eta$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$D_{LL}/u''^2, D_{NN}/u''^2$', 'interpreter', 'latex', 'fontsize', font_size);
set(legend,'interpreter','latex','fontsize',font_size,'location','southeast','numcolumns',2);
ylim([0 3]);
xlim([0 rvec(end)/eta_ref]);
set(gca,'fontsize',font_size,'TickLabelInterpreter','latex');

% SLL and SNN (sums of velocities)
nexttile;
plot(rvec/eta_ref, SLL_cond_r / u_prime^2, 'r.', 'DisplayName', '$S_{LL}$ hist');
hold on;
plot(rvec/eta_ref, SNN_cond_r / u_prime^2, 'b.', 'DisplayName', '$S_{LL}$ hist');
plot(rvec/eta_ref, SLL / u_prime^2, 'k-', 'DisplayName', '$S_{NN}$ MLE', 'LineWidth', 1.5);
plot(rvec/eta_ref, SNN / u_prime^2, 'k--', 'DisplayName', '$S_{NN}$ MLE', 'LineWidth', 1.5);
plot([1 1]*box_size/eta_ref, [0 5], 'k--', 'HandleVisibility', 'off')

ylim([0 5]);
xlim([0 rvec(end)/eta_ref]);

pbaspect([4/3 1 1]);
xlabel('$r/\eta$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$S_{LL}/u''^2, S_{NN}/u''^2$', 'interpreter', 'latex', 'fontsize', font_size);
set(legend,'interpreter','latex','fontsize',font_size,'location','southeast','numcolumns',2);
set(gca,'fontsize',font_size,'TickLabelInterpreter','latex');

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% fit isotropic gaussian process model to histogram data

%% input parameters
% change this path to where you have saved the PIGLET dataset
src_dir             = 'L:\ptvdata\PIGLET\hit\';
% specify which dataset to process
dataset             = 'bigbox32x/noise1';
% specify where the model is saved
model_pat           = '%s/%s/models/IsotropicGP.mat';
% font size for plots
font_size           = 24;

%% load
model_file          = sprintf(model_pat, src_dir, dataset);

fprintf('loading %s\n', model_file);
fs                  = load(model_file);
gpmodel             = fs.gpmodel;

rvec                = gpmodel.rvec;
box_size            = rvec(end)/sqrt(3);
kappa               = gpmodel.kappa;

% reference data stored in model
flow                = gpmodel.flow;
nu                  = flow.parameters.nu;
tau_eta_ref         = 1/sqrt(flow.moments.enstrophy(512));
eta_ref             = flow.eta;

fprintf('done\n');

%% override wavenumber axis
warning('override wavenumber axis')
gpmodel.kappa       = 1:256;
gpmodel.n_kappa     = length(gpmodel.kappa);

%% fit using log likelihood model
fprintf('fitting maximum likelihood estimate\n')
gpmodel.fit(rvec(end), ...
    'InitialGuess', 'zero', ...
    'Algorithm', 'sqp');

%% fit structure functions using histogram
rvec                = gpmodel.rvec;
DLL_cond_r          = gpmodel.DLL_sum ./ gpmodel.r_hist;
DNN_cond_r          = gpmodel.DNN_sum ./ gpmodel.r_hist;
SLL_cond_r          = gpmodel.SLL_sum ./ gpmodel.r_hist;
SNN_cond_r          = gpmodel.SNN_sum ./ gpmodel.r_hist;

RLL_cond_r          = gpmodel.u_var - DLL_cond_r/2;
RNN_cond_r          = gpmodel.u_var - DNN_cond_r/2;

%% evaluate correlation functions
% typical velocity 
u_prime             = sqrt(gpmodel.u_var);
lag0                = find(gpmodel.lags==0);

% velocity-velocity correlation
[RLL, RNN]          = gpmodel.correlation(gpmodel.rvec);
[RLL0, RNN0]        = gpmodel.correlation(0);
DLL                 = 2*(RLL0 - RLL);
DNN                 = 2*(RNN0 - RNN);
SLL                 = 2*(RLL0 + RLL);
SNN                 = 2*(RNN0 + RNN);

kfine               = logspace(-4, 0, 1e4) * max(gpmodel.kappa) * 2;
E3D                 = gpmodel.energySpectralDensity(kfine);

%% acceleration noise variance
% assuming position error is uncorrelated in time, 
% <eps_u^2> = sum(fs.Ustencil.^2) <eps_x>^2
% <eps_a^2> = sum(fs.Astencil.^2) <eps_x>^2
gpmodel.accNoiseVariance = gpmodel.noiseVariance * sum(fs.Astencil.^2) / sum(fs.Ustencil.^2);

%% evaluate dissipation from fit
% evaluate mean square gradient from correlation function
[dRLL2_0,dRNN2_0]   = gpmodel.correlation(0, 'Derivative', 2);
du1dx1_sq           = -dRLL2_0(gpmodel.lags==0);
epsilon             = 15*nu*du1dx1_sq;
tau_eta             = sqrt(nu/epsilon);

%% report measurement noise
fprintf('<u^2> (direct): %g\n', gpmodel.u_var);
fprintf('RLL(0)        : %g\n', RLL0);
fprintf('vel noise     : %g (sigma_u = %g)\n', gpmodel.noiseVariance, sqrt(gpmodel.noiseVariance));
fprintf('acc noise     : %g (sigma_a = %g)\n', gpmodel.accNoiseVariance, sqrt(gpmodel.accNoiseVariance));
fprintf('SNR           : %0.1f dB\n', -10*log10(gpmodel.noiseVariance/gpmodel.u_var));
fprintf('\n');
fprintf('tau_eta       : %g\n', tau_eta);
fprintf('tau_eta_ref   : %g\n', tau_eta_ref);

%% save
fs.gpmodel          = gpmodel;
fprintf('saving to %s\n', model_file);
save(model_file, '-v7.3', '-struct', 'fs');

%% plot the correlation functions
figure(1);
clf;
plot(rvec/eta_ref, RLL / RLL(1), 'r-', 'DisplayName', '$R_{LL}$ Fit', 'LineWidth', 2);
hold on;
plot(rvec/eta_ref, RLL_cond_r/ RLL(1), 'r.', 'DisplayName', '$R_{LL}$ Hist.');

plot(rvec/eta_ref, RNN / RNN(1), 'b-', 'DisplayName', '$R_{NN}$', 'LineWidth', 2);
plot(rvec/eta_ref, RNN_cond_r/ RNN(1), 'b.', 'DisplayName', '$R_{NN}$ Hist.');

plot([1 1]*box_size/eta_ref, [-1 1], 'k--', 'HandleVisibility', 'off')

pbaspect([4/3 1 1]);
ylim([-0.2 1]);
xlim([0 rvec(end)/eta_ref]);
xlabel('$r$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$R_{LL}/{u''}^2, R_{NN}/{u''}^2$', 'interpreter', 'latex', 'fontsize', font_size);
set(legend,'interpreter','latex','fontsize',font_size,'location','southeast','numcolumns',2);
set(gca,'fontsize',font_size,'TickLabelInterpreter','latex');
hold on;

exportgraphics(gcf, 'figures/hit_isotropic_correlation.png', 'ContentType', 'Image');

%% plot the energy spectrum
figure(2);
clf;
loglog(kfine * eta_ref, E3D, 'k-', 'DisplayName', 'ML Fit', 'linewidth',2)
hold on;
E_k41 = 1.5 * epsilon^(2/3)*kappa.^(-5/3); % Equation 6.239 from Pope(2000) with C=1.5
loglog(kappa * eta_ref, E_k41, 'k--', 'DisplayName', '$1.5 \epsilon^{2/3}\kappa^{-5/3}$')
xlabel('$\kappa \eta$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$E(\kappa)$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'fontsize',font_size,'ticklabelinterpreter','latex');
%ylim([1e-6 1]);
set(legend,'interpreter','latex','location','south')
pbaspect([4/3 1 1]);
set(gca,'ytick',10.^(-12:2:0));
set(gca,'xtick',10.^(-4:1));

exportgraphics(gcf, 'figures/hit_energy_spectrum.png', 'ContentType', 'Image');

%% plot structure functions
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
ylabel('$D_{LL}/{u''}^2, D_{NN}/{u''}^2$', 'interpreter', 'latex', 'fontsize', font_size);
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
ylabel('$S_{LL}/{u''}^2, S_{NN}/{u''}^2$', 'interpreter', 'latex', 'fontsize', font_size);
set(legend,'interpreter','latex','fontsize',font_size,'location','southeast','numcolumns',2);
set(gca,'fontsize',font_size,'TickLabelInterpreter','latex');

exportgraphics(gcf, 'figures/hit_isotropic_structure_functions.png', 'ContentType', 'Image');


%% plot kernel hyperparameters
figure(4);
clf;
loglog(gpmodel.kappa, gpmodel.theta_U, 'ko');
xlabel('$\kappa$', 'interpreter','latex','fontsize',font_size);
ylabel('$\theta$', 'interpreter','latex','fontsize',font_size);
pbaspect([4/3 1 1]);
set(gca,'fontsize',font_size,'TickLabelInterpreter','latex');
title('Kernel Hyperparameters', 'interpreter','latex','fontsize',font_size);
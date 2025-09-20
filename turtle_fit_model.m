%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% fit isotropic gaussian process model to histogram data
addpath(genpath([fileparts(mfilename('fullpath')) '/core']));

%% input parameters
sim_dir             = 'L:\turtle\p512';
sim_name            = 'p512';
sim_pat             = '%s/%s.h5';
correl_pat          = '%s/downsample2x/noise3/GPModel_kmax1.mat';

font_size           = 24;

%% load hdf5 with statistics
sim_file            = sprintf(sim_pat, sim_dir, sim_name);
fprintf('loading simulation information from %s\n', sim_file);
flow                = turtle_parameters(sim_file);
nu                  = flow.parameters.nu;
tau_eta_ref         = 1/sqrt(flow.moments.enstrophy(512));
eta_ref             = sqrt(nu*tau_eta_ref);
flow.epsilon        = flow.nu/flow.tau_eta^2;

%% load
correl_file         = sprintf(correl_pat, sim_dir);
fprintf('loading %s\n', correl_file);
fs                  = load(correl_file);
correlation         = fs.correlation;
delta_iter          = fs.delta_iter;
n_delta             = length(delta_iter);
k0                  = find(delta_iter==0);
rvec                = correlation.rvec;
box_size            = rvec(end)/sqrt(3);
kappa               = correlation.kappa;
fprintf('done\n');

%% override wavenumber axis
warning('Overriding wavenumber axis')
kappa = 0 : 2 : 128;
correlation.kappa = kappa;
correlation.n_kappa = length(kappa);

%% fit using log likelihood model
fprintf('fitting maximum likelihood estimate\n')
correlation.fit(rvec(end), 'uniform');

%% fit structure functions using histogram
rvec                = correlation.rvec;
DLL_cond_r          = correlation.DLL_sum ./ correlation.r_hist;
DNN_cond_r          = correlation.DNN_sum ./ correlation.r_hist;
SLL_cond_r          = correlation.SLL_sum ./ correlation.r_hist;
SNN_cond_r          = correlation.SNN_sum ./ correlation.r_hist;

RLL_cond_r          = correlation.u_var - DLL_cond_r/2;
RNN_cond_r          = correlation.u_var - DNN_cond_r/2;

%% evaluate correlation functions
% typical velocity 
u_prime             = sqrt(correlation.u_var);
a_prime             = sqrt(correlation.a_var);
lag0                = find(correlation.lags==0);

% velocity-velocity correlation
[RLL, RNN]          = correlation.correlation(correlation.rvec);
[RLL0, RNN0]        = correlation.correlation(0);
DLL                 = 2*(RLL0 - RLL);
DNN                 = 2*(RNN0 - RNN);
SLL                 = 2*(RLL0 + RLL);
SNN                 = 2*(RNN0 + RNN);

E11                 = sum(correlation.theta_U) - cumsum(correlation.theta_U);

%% evaluate dissipation from fit
% evaluate mean square gradient from correlation function
[dRLL2_0,dRNN2_0]   = correlation.correlation(0, 2);
du1dx1_sq           = -dRLL2_0(correlation.lags==0);
epsilon             = 15*nu*du1dx1_sq;
tau_eta             = sqrt(nu/epsilon);

%% report measurement noise
fprintf('<u^2> (direct): %g\n', correlation.u_var);
fprintf('RLL(0)        : %g\n', RLL0);
fprintf('noise         : %g\n', correlation.noiseVariance);
fprintf('SNR           : %0.1f dB\n', -10*log10(correlation.noiseVariance/correlation.u_var));
fprintf('\n');
fprintf('tau_eta       : %g\n', tau_eta);
fprintf('tau_eta_ref   : %g\n', tau_eta_ref);

%% save
fs.correlation      = correlation;
fprintf('saving to %s\n', correl_file);
save(correl_file, '-v7.3', '-struct', 'fs');
%warning('NOT SAVED')

%% plot the energy spectrum
figure(1);
clf;
loglog(kappa * eta_ref, E11, 'kx', 'DisplayName', 'ML Fit')
hold on;
loglog(kappa * eta_ref, kappa.^(-5/3), 'k--', 'DisplayName', '$\kappa^{-5/3}$')
xlabel('$\kappa \eta$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$E_{11}$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'fontsize',font_size,'ticklabelinterpreter','latex');
ylim([1e-6 1]);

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
xlabel('$r/\eta$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$R_{LL}/u''^2, R_{NN}/u''^2$', 'interpreter', 'latex', 'fontsize', font_size);
set(legend,'interpreter','latex','fontsize',font_size,'location','southeast','numcolumns',2);
set(gca,'fontsize',font_size,'TickLabelInterpreter','latex');
hold on;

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

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% compare correlation functions obtained by regression to ground truth
addpath(genpath([fileparts(mfilename('fullpath')) '/core']));

%% input parameters
sim_dir             = 'L:\turtle\p512';
sim_name            = 'p512';
sim_pat             = '%s/%s.h5';
n_downsample        = 32;
%correl_pat          = '%s/downsample%dx/TwoPointSingleTimeCorrelation_t008160.mat';
correl_pat          = '%s/downsample%dx/noise0/TwoPointSingleTimeCorrelationSpectral_t016352_r3.mat';
%correl_pat          = '%s/downsample%dx/noise0/TwoPointSingleTimeCorrelationSpectral_t016352.mat';
reference_pat       = '%s/%s_p016352_p016352_eulerian_reference.mat';
font_size           = 20;
fig_offset          = 200;

markers             = {'--', '--', '--'; 
                       '-', '-', '-'};
cmap                = brewermap(5,'Dark2');
idx                 = find(n_downsample == [2 8 32]);
color               = cmap(idx,:);
marker1             = markers{1,idx};
marker2             = markers{2,idx};


%% load hdf5 with statistics
sim_file            = sprintf(sim_pat, sim_dir, sim_name);
fprintf('loading simulation information from %s\n', sim_file);
flow                = turtle_parameters(sim_file);
nu                  = flow.parameters.nu;
tau_eta_ref         = 1/sqrt(flow.moments.enstrophy(512));
eta_ref             = sqrt(nu*tau_eta_ref);

%% load correlation
correl_file         = sprintf(correl_pat, sim_dir, n_downsample);
fprintf('loading %s\n', correl_file);
fs                  = load(correl_file);
n_samples           = length(fs.subdomain_range);
correlation         = fs.correlation;
n_p_mean            = correlation.n_var_sum / n_samples;
rvec                = correlation.rvec;
box_size            = 64*diff(rvec(1:2));%rvec(end)/sqrt(3);
fprintf('done\n');
reference_file      = sprintf(reference_pat, sim_dir, sim_name);
fprintf('loading reference: %s\n', reference_file);
fs                  = load(reference_file);
reference           = fs.correlation;
clear fs;
fprintf('done\n');

%% evaluate
% velocity-velocity correlation
[RLL_uu, RNN_uu]  = correlation.correlation(correlation.rvec);
% velocity-velocity correlation
[RLL_uu_ref, RNN_uu_ref]  = reference.correlation(correlation.rvec);

% velocity variance, direct
lag0        = find(correlation.lags==0);
u_prime     = sqrt(correlation.u_var);
RLL_uu0     = RLL_uu(1,lag0);
RLL_uu0_ref = RLL_uu_ref(1,lag0);

%% evaluate dissipation from fit
% evaluate mean square gradient from correlation function
[dRLL2_0,dRNN2_0] = correlation.correlation(0, 2);
du1dx1_sq   = -dRLL2_0(correlation.lags==0);
epsilon     = 15*nu*du1dx1_sq;
tau_eta     = sqrt(nu/epsilon);

%% report measurement noise
u_noise_var = correlation.u_var - RLL_uu0;
fprintf('<u^2> (direct): %g\n', correlation.u_var);
fprintf('<u^2> (ref.):   %g\n', RLL_uu0_ref);
fprintf('RLL(0)        : %g\n', RLL_uu0);
fprintf('noise         : %g\n', u_noise_var);
fprintf('SNR           : %0.1f dB\n', -10*log10(u_noise_var/correlation.u_var));
fprintf('tau_eta       : %g\n', tau_eta);
fprintf('tau_eta_ref   : %g\n', tau_eta_ref);
fprintf('\n');

%% plot correlation functions
figure(fig_offset+3+idx);
clf;
ip=1;
eta_ref=1;
RLL_uu_lb = min(RLL_uu_ref,[],2);
RLL_uu_ub = max(RLL_uu_ref,[],2);
% longitudinal correlation function
legstr = sprintf('$R_{LL}, N_p \\approx 2^{%0.0f}$', log2(n_p_mean));% 2^ceil(log2(n_p_mean)));
plot(rvec/eta_ref, RLL_uu(:, ip)/u_prime^2, '--', ...
    'Color', color, ...
    'DisplayName', legstr);
hold on;
patch([rvec, flip(rvec)]/eta_ref, ...
    [RLL_uu_lb', flip(RLL_uu_ub')]/u_prime^2, 'k');
plot(rvec/eta_ref, RLL_uu_ref(:,ip)/RLL_uu0_ref, 'k--', ...
    'LineWidth', 1.5, ...
    'DisplayName', '$R_{LL}$ Ref.');

legstr = sprintf('$R_{NN}, N_p \\approx 2^{%0.0f}$', log2(n_p_mean));% 2^ceil(log2(n_p_mean)));
plot(rvec/eta_ref, RNN_uu(:, ip)/u_prime^2, '-', ...
    'Color', color, ...
    'DisplayName', legstr);
plot(rvec/eta_ref, RNN_uu_ref(:,ip)/RLL_uu0_ref, 'k-', ...
    'LineWidth', 1.5, ...
    'DisplayName', '$R_{NN}$ Ref.');

xlabel('$r$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$R_{LL}/u''^2, R_{NN}/u''^2$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
pbaspect([4/3 1 1]);
ylim([-0.2 1]);
xlim(rvec([1 end])/eta_ref);
plot([box_size box_size]/eta_ref, [-1 1], 'k:','handlevisibility','off');
box on;


set(legend,'interpreter','latex','fontsize',font_size,'location','northeast','numcolumns',2);
set(gcf,'color','w');

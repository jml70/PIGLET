%% input parameters
n_downsample            = [32 8 2];
noise_level             = 1;
nboot                   = 1000;% number of bootstrap samples

src_dir                 = 'L:\turtle\p512_decay\';
recon_stat_pat          = '%s/bigbox%dx/noise%d/exact128_statistics.mat';
fig_label_pat           = '$\\sigma_u/u'' = %0.1f\\%%$, linear';
fig_offset              = 30;
marker                  = 'o-';
flow                    = turtle_parameters('L:\turtle\p512\p512.h5');
tau_norm                = flow.tau_eta;
u_norm                  = flow.u_prime;
L_norm                  = flow.eta;
a_norm                  = flow.eta / flow.tau_eta^2;

cmap                    = brewermap(5, 'Dark2');
markercolour            = cmap(noise_level+1,:);

font_size               = 20;

%% load statistics
n_cases                 = length(n_downsample);
% errors sampled on fields
ui_mse_vav              = zeros(n_cases, 3);
ui_mse_confidence       = zeros(n_cases, 2);
ui_uncertainty_vav      = zeros(n_cases, 3);
wi_mse_vav              = zeros(n_cases, 3);
wi_mean_square          = zeros(n_cases, 3);

% error sampled on tracers
ap_mse                  = zeros(n_cases, 3);
ap_noise                = zeros(n_cases, 3);
up_noise                = zeros(n_cases, 3);
ap_rms                  = zeros(n_cases, 1); % RMS acceleration
p_ref_rms               = zeros(n_cases, 1);
p_error_rms             = zeros(n_cases, 1);

rho_p_mean              = zeros(n_cases, 1);
n_p_mean                = zeros(n_cases, 1);
n_samples               = zeros(n_cases, 1);

for k = 1 : n_cases
    stat_file           = sprintf(recon_stat_pat, src_dir, n_downsample(k), noise_level);
    fprintf('loading %s\n', stat_file);
    tic;
    stat                = load(stat_file);
    toc;
    ui_mse_vav(k,:)     = stat.ui_mse_vav;
    ui_uncertainty_vav(k,:)=stat.ui_uncertainty_vav;
    n_samples(k)        = length(stat.n_p_recon);
    ap_mse(k,:)         = stat.ap_error_ms'; % acceleration error
    ap_noise(k,:)       = stat.ap_noise_ms'; % input acceleration noise
    up_noise(k,:)       = stat.up_noise_ms'; % input velocity noise
    ap_rms(k)           = sqrt(mean(stat.ap_ms_ref)); % rms acceleration of reference data
    p_ref_rms(k)            = sqrt(mean(stat.p_ref_ms,'all'));
    p_error_rms(k)      = sqrt(mean(stat.p_error_ms,'all'));

    ui_mse_confidence(k,:)= bootci(nboot, {@mean, mean(stat.ui_mse_sample,2)}, 'Type', 'bca');

    rho_p_mean(k)       = stat.rho_p_mean;
    n_p_mean(k)         = mean(stat.n_p_recon);%stat.n_p_mean;
    for c = 1 : 3
        wi_mse_vav(k,c)     = trapz(stat.x1vec, stat.wiwj_error(:,c,c))/diff(stat.x1vec([1 end]));
        wi_mean_square(k,c) = trapz(stat.x1vec, stat.wiwj_ref(:,c,c))  /diff(stat.x1vec([1 end]));
    end

    if n_samples(k) ~= 64
        warning('wrong number of samples in %s (got %d)', stat_file, n_samples(k));
    end
end

% average error over all velocity components
ui_mse_vav          = mean(ui_mse_vav,2);
wi_mse_vav          = mean(wi_mse_vav,2);
ui_uncertainty_vav  = mean(ui_uncertainty_vav,2);
ap_rms_error        = sqrt(mean(ap_mse,2));
up_rms_noise        = sqrt(mean(up_noise,2));
ap_rms_noise        = sqrt(mean(ap_noise,2));
a_rms               = ap_rms(1); % measured at highest seeding concentration

% create label for figures
NSR                 = up_rms_noise/flow.u_prime; % noise to signal ratio
fig_label           = sprintf(fig_label_pat, 100*mean(NSR));

%% plot velocity error
figure(fig_offset+1);
clf;

% errorbar(rho_p_mean*L_norm^3,  ...
%     ui_mse_vav_iso/u_norm^2, ...
%     (ui_mse_vav_iso-ui_mse_confidence(:,1))/u_norm^2, ...
%     (ui_mse_confidence(:,2)-ui_mse_vav_iso)/u_norm^2, ...
%     'color',markercolour,...
%     'DisplayName', dset, 'Linewidth', 1.5)
loglog(rho_p_mean*L_norm^3, ...
   ui_mse_vav/u_norm^2, marker, ...
   'color', markercolour, ...
   'DisplayName', fig_label, ...
   'LineWidth', 1.5);
hold on
%loglog(rho_p_mean*L_norm^3, sum(ui_uncertainty_vav,2)/u_norm^2, marker, ...
%    'color', markercolour, 'markerfacecolor', markercolour, ...
%    'DisplayName', dset, ...
%    'LineWidth', 1.5);

%plot(n_p_mean([1 end]), [1 1]*0.01^2/u_norm^2, 'k--', ...
%    'linewidth', 1.5, ...
%    'DisplayName', '$\sigma = 0.01U_b$')
%xlim([0.5*min(n_p_mean) 2*max(n_p_mean)]);
xlim([0.5*min(rho_p_mean) 2*max(rho_p_mean)]*L_norm^3);
ylim([1e-3 1e-1]);
pbaspect([4/3 1 1]);
set(gca, 'ticklabelinterpreter', 'latex', 'fontsize', font_size);
set(legend, 'interpreter', 'latex', 'fontsize', font_size);
xlabel('$\rho_p \eta^3$', 'interpreter', 'latex', 'fontsize', font_size);
%ylabel('$\langle \Delta u_i^2 \rangle^+$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$\langle \Delta u^2 \rangle / {u''}^2$', 'interpreter', 'latex', 'fontsize', font_size);

box on;
set(gca,'xscale','log','yscale','log')

%% plot vorticity error
figure(fig_offset+2);
clf;

loglog(rho_p_mean*L_norm^3, ...
    wi_mse_vav * tau_norm^2, marker, ...
    'color', markercolour, ...
    'DisplayName', fig_label, ...
    'LineWidth', 1.5);

xlim([0.5*min(rho_p_mean) 2*max(rho_p_mean)]*L_norm^3);
%ylim([1e-4 1e-1]);
ylim([1e-2 4e-1]);
pbaspect([4/3 1 1]);
set(gca, 'ticklabelinterpreter', 'latex', 'fontsize', font_size);
set(legend, 'interpreter', 'latex', 'fontsize', font_size);
xlabel('$\rho_p \eta^3$', 'interpreter', 'latex', 'fontsize', font_size);
%ylabel('$\langle \Delta \omega_i^2 \rangle^+$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$\langle \Delta \omega^2 \rangle \tau_\eta^2$', 'interpreter', 'latex', 'fontsize', font_size);

box on;

%% plot acceleration error
figure(fig_offset+3);
clf;

% acceleration error
loglog(rho_p_mean*L_norm^3, ...
    ap_rms_error.^2 ./ ap_rms.^2, marker, ...
    'color', markercolour, ...
    'DisplayName', fig_label, ...
    'LineWidth', 1.5);
hold on;
% acceleration noise
loglog([1e-4 1e-1], ...
    mean(ap_rms_noise.^2)*[1 1]/a_rms^2, ':', ...
    'color', markercolour, ...
    'HandleVisibility', 'off', ...
    'LineWidth', 1.5);

% pressure error
loglog(rho_p_mean*L_norm^3, ...
    p_error_rms.^2 ./ p_ref_rms.^2, marker, ...
    'color', markercolour, ...
    'DisplayName', fig_label, ...
    'LineStyle', '--',...
    'LineWidth', 1.5);


xlim([0.5*min(rho_p_mean) 2*max(rho_p_mean)]*L_norm^3);
%ylim([1e-4 1e-1]);
ylim([0.005 1]);
pbaspect([4/3 1 1]);
set(gca, 'ticklabelinterpreter', 'latex', 'fontsize', font_size);
set(legend, 'interpreter', 'latex', 'fontsize', font_size);
xlabel('$\rho_p \eta^3$', 'interpreter', 'latex', 'fontsize', font_size);
%ylabel('$\langle \Delta \omega_i^2 \rangle^+$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$\langle \Delta a^2 \rangle / a_{rms}^2$ or $\langle \Delta p^2 \rangle/ p_{rms}^2$', 'interpreter', 'latex', 'fontsize', font_size);

box on;
addpath([pwd '/../shenfun/'])

%% input parameters
dset_id                 = 8;
n_downsample            = [2 8 32];
nboot                   = 1000;% number of bootstrap samples
cmap                    = brewermap(5, 'Dark2');

switch(dset_id)
case 1
    src_dir             = 'L:\shenfun\Re180\';
    recon_stat_pat      = '%s/downsample%dx/t050000/noise0-old/kriging_statistics.mat';
    fig_offset          = 0;
    fig_dir             = sprintf('./article/tcf/downsample%dx/kriging-noise0-old/', n_downsample);
    marker              = 'o-';
    dset                = 'GPR, $\sigma = 0$';
    tau_norm            = flow.tau_nu;
    u_norm              = flow.u_tau;
case 2
    src_dir             = 'L:\shenfun\Re180\';
    recon_stat_pat      = '%s/downsample%dx/t050000/noise1-old/kriging_statistics.mat';
    fig_offset          = 10;
    fig_dir             = sprintf('./article/tcf/downsample%dx/kriging-noise1-old/', n_downsample);
    marker              = 's-';
    dset                = 'GPR, $\sigma = 0.01 U_b$';
    tau_norm            = flow.tau_nu;
    u_norm              = flow.u_tau;
case 3
    src_dir             = 'L:\shenfun\Re180\';
    recon_stat_pat      = '%s/downsample%dx/t050000/noise0/vicplus_statistics.mat';
    fig_offset          = 20;
    fig_dir             = sprintf('./article/tcf/downsample%dx/vicplus-noise0/', n_downsample);
    marker              = '+-';
    dset                = 'VIC+, $\sigma = 0$';
    tau_norm            = flow.tau_nu;
    u_norm              = flow.u_tau;
case 4
    src_dir             = 'L:\shenfun\Re180\';
    recon_stat_pat      = '%s/downsample%dx/t050000/noise1/vicplus_statistics.mat';
    fig_offset          = 30;
    fig_dir             = sprintf('./article/tcf/downsample%dx/vicplus-noise1/', n_downsample);
    marker              = 'x-';
    dset                = 'VIC+, $\sigma = 0.01 U_b$';
    tau_norm            = flow.tau_nu;
    u_norm              = flow.u_tau;
case 5
    src_dir             = 'L:\turtle\p512\';
    recon_stat_pat      = '%s/downsample%dx/t016352/noise0/kriging_statistics.mat';
    fig_offset          = 0;
    fig_dir             = sprintf('./article/hit/downsample%dx/kriging-noise0/', n_downsample);
    marker              = 'o-';
    dset                = 'GPR, $\sigma = 0$';
    flow                = turtle_parameters('L:\turtle\p512\p512.h5');
    tau_norm            = flow.tau_eta;
    u_norm              = flow.u_prime;
    L_norm              = flow.eta;
    markercolour        = cmap(1,:);
case 6
    src_dir             = 'L:\turtle\p512\';
    recon_stat_pat      = '%s/downsample%dx/t016352/noise1/kriging_statistics.mat';
    fig_offset          = 20;
    fig_dir             = sprintf('./article/hit/downsample%dx/kriging-noise1/', n_downsample);
    marker              = 'o-';
    dset                = 'GPR, $\sigma = 0.01 u''$';
    flow                = turtle_parameters('L:\turtle\p512\p512.h5');
    tau_norm            = flow.tau_eta;
    u_norm              = flow.u_prime;
    L_norm              = flow.eta;
    markercolour        = cmap(2,:);
case 7 
    src_dir             = 'L:\turtle\p512\';
    recon_stat_pat      = '%s/downsample%dx/t016352/noise3/kriging_statistics.mat';
    fig_offset          = 20;
    fig_dir             = sprintf('./article/hit/downsample%dx/kriging-noise3/', n_downsample);
    marker              = 'o-';
    dset                = 'GPR, $\sigma = 0.03u''$';
    tau_norm            = flow.tau_eta;
    u_norm              = flow.u_prime;
    L_norm              = flow.eta;
    markercolour        = cmap(3,:);
case 8 
    src_dir             = 'L:\turtle\p512\';
    recon_stat_pat      = '%s/downsample%dx/t016352/noise3/kriging_statistics_1.50h.mat';
    fig_offset          = 30;
    fig_dir             = sprintf('./article/hit/downsample%dx/kriging-noise3/', n_downsample);
    marker              = 's-';
    dset                = 'Na{\"i}ve GPR, $\sigma = 0.03u''$';
    tau_norm            = flow.tau_eta;
    u_norm              = flow.u_prime;
    L_norm              = flow.eta;
    markercolour        = cmap(3,:);
case 9
    src_dir             = 'L:\turtle\p512\';
    recon_stat_pat      = '%s/downsample%dx/t016352/noise0/vicplus_statistics.mat';
    fig_offset          = 10;
    fig_dir             = sprintf('./article/hit/downsample%dx/vicplus-noise0/', n_downsample);
    marker              = '+-';
    dset                = 'VIC+, $\sigma = 0$';
    flow                = turtle_parameters('L:\turtle\p512\p512.h5');
    tau_norm            = flow.tau_eta;
    u_norm              = flow.u_prime;
    L_norm              = flow.eta;
    markercolour        = cmap(1,:);
case 10
    src_dir             = 'L:\turtle\p512\';
    recon_stat_pat      = '%s/downsample%dx/t016352/noise1/vicplus_statistics.mat';
    fig_offset          = 30;
    fig_dir             = sprintf('./article/hit/downsample%dx/vicplus-noise1/', n_downsample);
    marker              = '+-';
    dset                = 'VIC+, $\sigma = 0.01u''$';
    flow                = turtle_parameters('L:\turtle\p512\p512.h5');
    tau_norm            = flow.tau_eta;
    u_norm              = flow.u_prime;
    L_norm              = flow.eta;
    markercolour        = cmap(2,:);
case 11
    src_dir             = 'L:\turtle\p512\';
    recon_stat_pat      = '%s/downsample%dx/t016352/noise3/vicplus_statistics.mat';
    fig_offset          = 40;
    fig_dir             = sprintf('./article/hit/downsample%dx/vicplus-noise3/', n_downsample);
    marker              = '+-';
    dset                = 'VIC+, $\sigma = 0.03u''$';
    flow                = turtle_parameters('L:\turtle\p512\p512.h5');
    tau_norm            = flow.tau_eta;
    u_norm              = flow.u_prime;
    L_norm              = flow.eta;
    markercolour        = cmap(3,:);
otherwise
    error('unrecognised dataset %s', dset);
end

font_size               = 20;

%% load statistics
n_cases                 = length(n_downsample);
ui_mse_vav              = zeros(n_cases, 3);
ui_mse_confidence       = zeros(n_cases, 2);
ui_uncertainty_vav      = zeros(n_cases, 3);

wi_mse_vav              = zeros(n_cases, 3);
wi_mean_square          = zeros(n_cases, 3);
rho_p_mean              = zeros(n_cases, 1);
n_p_mean                = zeros(n_cases, 1);
for k = 1 : n_cases
    stat_file           = sprintf(recon_stat_pat, src_dir, n_downsample(k));
    fprintf('loading %s\n', stat_file);
    tic;
    stat                = load(stat_file);
    toc;
    ui_mse_vav(k,:)     = stat.ui_mse_vav;
    ui_uncertainty_vav(k,:)=stat.ui_uncertainty_vav;

    ui_mse_confidence(k,:)= bootci(nboot, {@mean, mean(stat.ui_mse_sample,2)}, 'Type', 'bca');

    rho_p_mean(k)       = stat.rho_p_mean;
    n_p_mean(k)         = mean(stat.n_p_recon);%stat.n_p_mean;
    for c = 1 : 3
        wi_mse_vav(k,c)     = trapz(stat.x1vec, stat.wiwj_error(:,c,c))/diff(stat.x1vec([1 end]));
        wi_mean_square(k,c) = trapz(stat.x1vec, stat.wiwj_ref(:,c,c))  /diff(stat.x1vec([1 end]));
    end
end

% average error over all velocity components
ui_mse_vav_iso = mean(ui_mse_vav,2);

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
   mean(ui_mse_vav,2)/u_norm^2, marker, ...
   'color', markercolour, ...
   'DisplayName', dset, ...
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
ylim([1e-3 1]);
pbaspect([4/3 1 1]);
set(gca, 'ticklabelinterpreter', 'latex', 'fontsize', font_size);
set(legend, 'interpreter', 'latex', 'fontsize', font_size);
xlabel('$\rho_p \eta^3$', 'interpreter', 'latex', 'fontsize', font_size);
%ylabel('$\langle \Delta u_i^2 \rangle^+$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$\langle |\Delta \mathbf{u}|^2 \rangle / {u''}^2$', 'interpreter', 'latex', 'fontsize', font_size);

box on;
set(gca,'xscale','log','yscale','log')

%% plot vorticity error
figure(fig_offset+2);
clf;

loglog(rho_p_mean*L_norm^3, ...
    sum(wi_mse_vav,2) * tau_norm^2, marker, ...
    'color', markercolour, ...
    'DisplayName', dset, ...
    'LineWidth', 1.5);

xlim([0.5*min(rho_p_mean) 2*max(rho_p_mean)]*L_norm^3);
%ylim([1e-4 1e-1]);
ylim([8e-2 1e0]);
pbaspect([4/3 1 1]);
set(gca, 'ticklabelinterpreter', 'latex', 'fontsize', font_size);
set(legend, 'interpreter', 'latex', 'fontsize', font_size);
xlabel('$\rho_p \eta^3$', 'interpreter', 'latex', 'fontsize', font_size);
%ylabel('$\langle \Delta \omega_i^2 \rangle^+$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$\langle \Delta \omega^2 \rangle \tau_\eta^2$', 'interpreter', 'latex', 'fontsize', font_size);

box on;

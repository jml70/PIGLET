addpath([pwd '/../shenfun/'])

%% input parameters
dset_id                 = 6;
n_downsample            = [2 8 32];

switch(dset_id)
case 1
    src_dir             = 'L:\shenfun\Re180\';
    recon_stat_pat      = '%s/downsample%dx/t050000/noise0-old/kriging_statistics.mat';
    fig_offset          = 0;
    fig_dir             = sprintf('./article/tcf/downsample%dx/kriging-noise0-old/', n_downsample);
    marker              = 'o-';
    dset                = 'Kriging, $\sigma_u = 0$';
    tau_norm            = flow.tau_nu;
    u_norm              = flow.u_tau;
case 2
    src_dir             = 'L:\shenfun\Re180\';
    recon_stat_pat      = '%s/downsample%dx/t050000/noise1-old/kriging_statistics.mat';
    fig_offset          = 10;
    fig_dir             = sprintf('./article/tcf/downsample%dx/kriging-noise1-old/', n_downsample);
    marker              = 's-';
    dset                = 'Kriging, $\sigma_u = 0.01 U_b$';
    tau_norm            = flow.tau_nu;
    u_norm              = flow.u_tau;
case 3
    src_dir             = 'L:\shenfun\Re180\';
    recon_stat_pat      = '%s/downsample%dx/t050000/noise0/vicplus_statistics.mat';
    fig_offset          = 20;
    fig_dir             = sprintf('./article/tcf/downsample%dx/vicplus-noise0/', n_downsample);
    marker              = '+-';
    dset                = 'VIC+, $\sigma_u = 0$';
    tau_norm            = flow.tau_nu;
    u_norm              = flow.u_tau;
case 4
    src_dir             = 'L:\shenfun\Re180\';
    recon_stat_pat      = '%s/downsample%dx/t050000/noise1/vicplus_statistics.mat';
    fig_offset          = 30;
    fig_dir             = sprintf('./article/tcf/downsample%dx/vicplus-noise1/', n_downsample);
    marker              = 'x-';
    dset                = 'VIC+, $\sigma_u = 0.01 U_b$';
    tau_norm            = flow.tau_nu;
    u_norm              = flow.u_tau;
case 5
    src_dir             = 'L:\turtle\p512\';
    recon_stat_pat      = '%s/downsample%dx/t016352/noise1/kriging_statistics_r3.mat';
    fig_offset          = 0;
    fig_dir             = sprintf('./article/hit/downsample%dx/kriging-noise0/', n_downsample);
    marker              = 'o-';
    dset                = 'Kriging, $\sigma_u = 0$';
    tau_norm            = 5.133269e-02;
    u_norm              = 8.028913e-01;
case 6
    src_dir             = 'L:\turtle\p512\';
    recon_stat_pat      = '%s/downsample%dx/t016352/noise1/vicplus_statistics.mat';
    fig_offset          = 10;
    fig_dir             = sprintf('./article/hit/downsample%dx/vicplus-noise0/', n_downsample);
    marker              = '+-';
    dset                = 'VIC+, $\sigma_u = 0$';
    tau_norm            = 5.133269e-02;
    u_norm              = 8.028913e-01;
otherwise
    error('unrecognised dataset %s', dset);
end
cmap                    = brewermap(6, 'Dark2');
markercolour            = cmap(dset_id,:);

font_size               = 20;

%% load statistics
n_cases                 = length(n_downsample);
ui_mse_vav              = zeros(n_cases, 3);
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
    rho_p_mean(k)       = stat.rho_p_mean;
    n_p_mean(k)         = mean(stat.n_p_recon);%stat.n_p_mean;
    for c = 1 : 3
%        wi_mse_vav(k,c)     = trapz(stat.x1vec, stat.wiwj_error(:,c,c))/diff(stat.x1vec([1 end]));
%        wi_mean_square(k,c) = trapz(stat.x1vec, stat.wiwj_ref(:,c,c))  /diff(stat.x1vec([1 end]));
    end
end

%% plot velocity error
figure(fig_offset+1);
clf;

loglog(n_p_mean, mean(ui_mse_vav,2)/u_norm^2, marker, ...
    'color', markercolour, ...
    'DisplayName', dset, ...
    'LineWidth', 1.5);
hold on
plot([500 20000], [1 1]*0.01^2/u_norm^2, 'k--', ...
    'linewidth', 1.5, ...
    'DisplayName', '$\sigma_u = 0.01U_b$')
xlim([500 20000]);
ylim([5e-3 1]);
pbaspect([4/3 1 1]);
set(gca, 'ticklabelinterpreter', 'latex', 'fontsize', font_size);
set(legend, 'interpreter', 'latex', 'fontsize', font_size);
xlabel('$N_p$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$\langle \Delta u_i^2 \rangle^+$', 'interpreter', 'latex', 'fontsize', font_size);
box on;

%% plot vorticity error
figure(fig_offset+2);
clf;

loglog(n_p_mean, mean(wi_mse_vav,2) * tau_norm^2, marker, ...
    'color', markercolour, ...
    'DisplayName', dset, ...
    'LineWidth', 1.5);

xlim([500 20000]);
ylim([1e-4 1e-1]);
pbaspect([4/3 1 1]);
set(gca, 'ticklabelinterpreter', 'latex', 'fontsize', font_size);
set(legend, 'interpreter', 'latex', 'fontsize', font_size);
xlabel('$N_p$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$\langle \Delta \omega_i^2 \rangle^+$', 'interpreter', 'latex', 'fontsize', font_size);
box on;
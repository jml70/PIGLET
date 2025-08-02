%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% plot statistics of flow behind square prism

%% input parameters
src_dir             = 'L:\ptvdata\Project_FlowMaster_250729_081330 John STB tracks\ds10/';
dset                = 'test100/epoch3';
%stat_pat            = '%s/%s/kriging_statistics.mat';
stat_pat            = '%s/%s/../../vicplus_statistics.mat';

marker              = '+';
fig_offset          = 100;
font_size           = 20;

%% load statistics
stat_file           = sprintf(stat_pat, src_dir, dset);
fprintf('loading statistics from %s\n', stat_file)
load(stat_file);
%{
    'src_dir', 'recon_pat', 'n_samples', 'dset', ...
    'domain_lim', 'domain', 'flow', ...
    'x1vec', 'x2vec', 'x3vec', 'x1m', 'x2m', 'x3m', 'n_grid', ...
    'xp', 'up', 'x_cross', 'u_cross_ref', 'u_cross_recon', ...
    'ui_recon', 'ui_uncertainty', ...
    'n_p_recon', 'n_p_mean', 'n_p_cross', 'rho_p_recon', 'rho_p_mean', ...
    'ui_mse', 'ui_rmse', 'ui_uncertainty_vav', ...
    'x1hist', 'x2hist', 'x3hist', ...
    'x1density', 'x2density', 'x3density', ...
    'x1x2hist', 'x1x3hist', 'x2x3hist', ...
    'x1x2density', 'x1x3density', 'x2x3density', ...
    'mean_error_x1x2', 'mean_error_x1x3', 'mean_error_x2x3', ...
    'uiuj_error_x1x2', 'uiuj_error_x1x3', 'uiuj_error_x2x3', ...
    'x1x2_error_hist', 'x1x3_error_hist', 'x2x3_error_hist', ...
    'z_score_bins', 'z_score_edges', 'z_score_hist', 'z_score_pdf', 'z_score_ms');%, ...
%}

%% report
fprintf('rms error in reconstruction:\n');
fprintf('   %6.3f %6.3f %6.3f\n', ui_rmse);
fprintf('mean square error:\n');
fprintf('   %6.3e + %6.3e + %6.3e = %0.3g\n', ui_mse, sum(ui_mse));

fprintf('standard uncertainty:\n');
fprintf('   %6.3f %6.3f %6.3f\n', sqrt(ui_uncertainty_vav));
fprintf('mean square uncertainty:\n');
fprintf('   %6.3e + %6.3e + %6.3e = %0.3g\n', ui_uncertainty_vav, sum(ui_uncertainty_vav));

%% plot number density of input data
figure(fig_offset + 1);
clf;
layout = tiledlayout(2,2);
max_density=.5e-3; % particles/mm^3
density= {x1x2density/domain(3), x1x3density/domain(2), x2x3density/domain(1)};
axis1  = {x1vec, x1vec, x2vec};
axis2  = {x2vec, x3vec, x3vec};
xstr   = {'$x$ [mm]', '$x$ [mm]', '$y$ [mm]'};
ystr   = {'$y$ [mm]', '$z$ [mm]', '$z$ [mm]'};

for p = 1 : 3
    nexttile;
    imagesc(axis1{p}, axis2{p}, density{p}');
    axis equal tight xy;
    
    xlim(axis1{p}([1 end]));
    ylim(axis2{p}([1 end]));
    clim([0 1]*max_density);
    xlabel(xstr{p}, 'interpreter','latex','fontsize',font_size);
    ylabel(ystr{p}, 'interpreter','latex','fontsize',font_size);
    cb = colorbar;
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
end

%% plot mean flow
figure(fig_offset + 2);
clf;
c       = 2;
scale   =.07;
ix3     = round(length(x3vec)/2);
bg      = Ui_mean(:,:,ix3,c)/ flow.U0;

% background
h       = pcolor(x2vec, x1vec, bg);
set(h,'edgecolor', 'none', 'FaceColor', 'interp');
hold on;
% reconstructed vectors
quiversc(x2m(:,:,ix3), x1m(:,:,ix3), Ui_mean(:,:,ix3,2), Ui_mean(:,:,ix3,1), scale, 'k');

axis equal tight xy;
cb=colorbar;
colormap(redblue);
xlim(x2vec([1 end]));
ylim(x1vec([1 end]));
clim([0.5 1.2]);
title(cb,'$U/U_\infty$', 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
colormap(brewermap(64,'PuBu'))
ylabel('$y$ [mm]', 'interpreter', 'latex', 'fontsize', font_size);
xlabel('$x$ [mm]', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);

%% Reynolds stress
figure(fig_offset + 3);
layout = tiledlayout(2,3);
for i = 1 : 3
    for j = i : 3
        nexttile;
        % background
        bg      = mean(uiuj_mean(:,:,:,i,j),3) / flow.U0^2;
        h       = pcolor(x2vec, x1vec, bg);
        set(h,'edgecolor', 'none', 'FaceColor', 'interp');
        hold on;
        
        axis equal tight xy;
        cb=colorbar;
        xlim(x2vec([1 end]));
        ylim(x1vec([1 end]));
        clim([-1 1]*0.2);

        cbtitle = sprintf('$\\langle u_%d u_%d \\rangle/U_\\infty^2$', i, j);
        title(cbtitle, 'interpreter', 'latex', 'fontsize', font_size);
        set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
        colormap(brewermap(64,'RdBu'))
        ylabel('$y$ [mm]', 'interpreter', 'latex', 'fontsize', font_size);
        xlabel('$x$ [mm]', 'interpreter', 'latex', 'fontsize', font_size);
        set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    end
end

%% plot mean square error from cross-validation
figure(fig_offset + 5);
clf;

layout = tiledlayout(2,2);
max_error=1e3; % (mm^2/s^2)
error  = {uiuj_error_x1x2, uiuj_error_x1x3, uiuj_error_x2x3};
axis1  = {x1vec, x1vec, x2vec};
axis2  = {x2vec, x3vec, x3vec};
xstr   = {'$x$ [mm]', '$x$ [mm]', '$y$ [mm]'};
ystr   = {'$y$ [mm]', '$z$ [mm]', '$z$ [mm]'};

for p = 1 : 3
    nexttile;
    avg_error = 1/3*(error{p}(:,:,1,1) + error{p}(:,:,2,2) + error{p}(:,:,3,3));
    imagesc(axis1{p}, axis2{p}, avg_error');
    axis equal tight xy;
    
    xlim(axis1{p}([1 end]));
    ylim(axis2{p}([1 end]));
    clim([0 1]*max_error);
    xlabel(xstr{p}, 'interpreter','latex','fontsize',font_size);
    ylabel(ystr{p}, 'interpreter','latex','fontsize',font_size);
    cb = colorbar;
end
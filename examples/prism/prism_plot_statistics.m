%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% plot statistics of flow behind square prism
addpath([pwd '/../misc'])
%% input parameters

dset_id             = 6;
dset_list           = { 'DS10_FP10/120L25/epoch5/', ...
                        'DS50_FP10/120L25/epoch5/', ...
                        'DS90_FP10/120L25/epoch5', ...
                        'DS10_FP10/VIC', ...
                        'DS50_FP10/VIC', ...
                        'DS90_FP10/VIC'};
src_dir             = 'L:\ptvdata\SquarePrism/';
dset                = dset_list{dset_id};
stat_pat            = '%s/%s/statistics.mat';
%stat_pat            = '%s/%s/../../vicplus_statistics.mat';

marker              = 'o';
fig_offset          = dset_id*100;
font_size           = 20;
origin              = [-13.0281 0 0]; % shift of origin

%% load statistics
stat_file           = sprintf(stat_pat, src_dir, dset);
fprintf('loading statistics from %s\n', stat_file)
load(stat_file);
x1vec = x1vec - origin(1);
x2vec = x2vec - origin(2);
x3vec = x3vec - origin(3);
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
tke = 1/2 * (uiuj_mean(:,:,:,1,1) + uiuj_mean(:,:,:,2,2) + uiuj_mean(:,:,:,3,3));
l_seeding = rho_p_mean^(-1/3);
%% report
mm_per_vx = ds.domain(1)/ds.domain_vx(1);

fprintf('rms error in reconstruction:\n');
fprintf('   %6.3f %6.3f %6.3f\n', ui_rmse);
fprintf('   %6.3f %6.3f %6.3f vx\n', ui_rmse / mm_per_vx * ds.dt);
fprintf('mean square error:\t\t');
fprintf('   %6.1f + %6.1f + %6.1f = %0.3g\n', ui_mse, sum(ui_mse));
fprintf('predicted uncertainty:\t\t');
fprintf('   %6.1f + %6.1f + %6.1f = %0.3g\n', cv_uncertainty_mean, sum(cv_uncertainty_mean));
fprintf('model noise:\t\t\t');
%fprintf('   %6.1f + %6.1f + %6.1f = %0.3g\n', ds.velNoiseVariance, sum(ds.velNoiseVariance));

fprintf('standard uncertainty:\t\t');
fprintf('   %6.3f %6.3f %6.3f\n', sqrt(ui_uncertainty_vav));
fprintf('mean square uncertainty:\t');
fprintf('   %6.1f + %6.1f + %6.1f = %0.3g\n', ui_uncertainty_vav, sum(ui_uncertainty_vav));

%% plot z-score histogram
z_score_cdf = cumsum(z_score_hist, 1) ./ sum(z_score_hist, 1);
z_score_cdf = [[0 0 0]; z_score_cdf];
cmap        = brewermap(6,'Dark2');

figure(fig_offset+7);
clf;

%patch([-1 -1 1 1]*2, [0 1 1 0], [1 1 1]*.9, 'HandleVisibility','off');
hold on;
plot([-4 4], normcdf([2 2]), 'k--', 'HandleVisibility','off');
plot([-4 4], normcdf([-2 -2]), 'k--', 'HandleVisibility','off');

plot(z_score_edges, normcdf(z_score_edges), 'k-', ...
    'LineWidth', 1.5, 'DisplayName', '$\mathbb{N}(0,1)$')
hold on;

marker = {'o-','s-','d-'};
for c = 1 : 3
    legstr = sprintf('$\\ell_p = %0.2f H, u_%d$', l_seeding/flow.H, c);
    plot(z_score_edges, z_score_cdf(:,c), marker{c}, 'color', cmap(dset_id,:), ...
        'DisplayName', legstr) ;
end

xlabel('$z = \Delta u_i / \sigma_u$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$F(z)$', 'interpreter', 'latex', 'fontsize', font_size);

xlim([-4 4]);
ylim([0 1]);
set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
pbaspect([4/3 1 1]);
set(legend,'interpreter','latex','fontsize',font_size,'location','northwest');

%% plot number density of input data
figure(fig_offset + 1);
clf;
%layout = tiledlayout(2,2);
max_density=4.5e-3; % particles/mm^3
density= {x1x2density/domain(3), x1x3density/domain(2), x2x3density/domain(1)};
axis1  = {x1vec/flow.H, x1vec, x2vec};
axis2  = {x2vec/flow.H, x3vec, x3vec};
xstr   = {'$x_1/H$', '$x$ [mm]', '$y$ [mm]'};
ystr   = {'$x_2/H$', '$z$ [mm]', '$z$ [mm]'};
cmap   = parula;%brewermap(64,'PuBu');

for p = 1% : 3
    nexttile;
    imagesc(axis2{p}, axis1{p}, density{p});
    axis equal tight xy;
    
    ylim(axis1{p}([1 end]));
    xlim(axis2{p}([1 end]));
    clim([0 1]*max_density);
    ylabel(xstr{p}, 'interpreter','latex','fontsize',font_size);
    xlabel(ystr{p}, 'interpreter','latex','fontsize',font_size);
    cb = colorbar;
    ylabel(cb, '$\rho_p$ [mm$^{-3}$]','interpreter','latex','fontsize',font_size);
    colormap(cmap);
    set([gca cb],'TickLabelInterpreter','latex','fontsize',font_size);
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
clf;
%layout = tiledlayout(2,3);
ij_order = [1 1; 2 2; 3 3; 1 2; 1 3; 2 3];

for plt = 1 %: 6
    i = ij_order(plt,1);
    j = ij_order(plt,2);
    nexttile;
    % background
    %bg = uiuj_mean(:,:,:,1,1);% + ui_uncertainty_mean(:,:,:,1);
    bg = mean(tke,3) / flow.U0^2;
    
    %bg      = mean(uiuj_mean(:,:,:,i,j),3) / flow.U0^2;
    %h       = pcolor(x2vec, x1vec, bg);
    h= contourf(x2vec/flow.H, x1vec/flow.H, bg, 15);
    %set(h,'edgecolor', 'none', 'FaceColor', 'interp');
    hold on;
    
    axis equal tight xy;
    cb=colorbar;
    xlim(x2vec([1 end])/flow.H);
    ylim(x1vec([1 end])/flow.H);

    %clim([-1 1]*0.1);
    clim([0 1]*0.2)

    %cbtitle = sprintf('$\\langle u_%d u_%d \\rangle/U_\\infty^2$', 2, 2);
    cbtitle = '$k/U_\infty^2$';
    title(cb, cbtitle, 'interpreter', 'latex', 'fontsize', font_size);
    set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
    colormap(brewermap(64,'PuBu'))
    ylabel('$x_2/H$', 'interpreter', 'latex', 'fontsize', font_size);
    xlabel('$x_1/H$', 'interpreter', 'latex', 'fontsize', font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
end

%% plot tke and mean profiles
figure(fig_offset + 4);
clf;
layout = tiledlayout(2,2,'TileSpacing','compact');

% steramwise velocity profile
nexttile;
cmap = jet(length(x2vec));

U_profile = mean(Ui_mean(:,:,:,2), 3);
for ix2 = 1 : 4 : length(x2vec)
    legstr=sprintf('$x_2 = %0.2fH$', x2vec(ix2)/flow.H);
    plot(x1vec/flow.H, U_profile(:,ix2)/flow.U0, '.-', 'color', cmap(ix2,:), 'DisplayName', legstr, 'LineWidth', 1.5);
    hold on;
end
xlim(x1vec([1 end])/flow.H);
pbaspect([4/3 1 1]);
ylabel('$U/U_\infty$', 'interpreter', 'latex', 'fontsize', font_size);
xlabel('$x_2/H$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca, 'TickLabelInterpreter', 'latex', 'fontsize', font_size);

% tke profile
nexttile;
tke_profile = mean(tke, 3);
cmap = jet(length(x2vec));
for ix2 = 1 : 4 : length(x2vec)
    legstr=sprintf('$x_2 = %0.2fH$', x2vec(ix2)/flow.H);
    plot(x1vec/flow.H, tke_profile(:,ix2)/flow.U0^2, '.-', 'color', cmap(ix2,:), 'DisplayName', legstr, 'LineWidth', 1.5);
    hold on;
end
xlim(x1vec([1 end])/flow.H)
pbaspect([4/3 1 1]);
ylabel('$k/U_\infty^2$', 'interpreter', 'latex', 'fontsize', font_size);
xlabel('$x_2/H$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);

% centreline velocity
nexttile;
ix1 = knnsearch(x1vec(:), 0, 'K', 1);
plot(x2vec/flow.H, U_profile(ix1,:)/flow.U0, 'ko-', 'MarkerFaceColor','k','DisplayName', '$U_{cl}/U_\infty$');
hold on;
U_cl_vs_x = csvread('lyn_ucentreline_vs_x.csv');
plot(U_cl_vs_x(:,1),U_cl_vs_x(:,2), 'ko', 'DisplayName', 'Lyn (2000)');
pbaspect([4/3 1 1]);
ylabel('$U_{cl}/U_\infty$', 'interpreter', 'latex', 'fontsize', font_size);
xlabel('$x_1/H$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca, 'TickLabelInterpreter', 'latex', 'fontsize', font_size);

% centreline tke
nexttile;
%plot(x2vec/flow.H, tke_profile(ix1,:)/flow.U0^2, 'ko-', 'MarkerFaceColor','k','DisplayName', '$U_{cl}/U_\infty$');
%hold on;

uprime_profile = sqrt(mean(uiuj_mean(:,:,:,2,2),3));
vprime_profile = sqrt(mean(uiuj_mean(:,:,:,1,1),3));
plot(x2vec/flow.H, uprime_profile(ix1,:)/flow.U0, 'ko-', 'MarkerFaceColor','k','DisplayName', '$u''/U_\infty$');
hold on;
plot(x2vec/flow.H, vprime_profile(ix1,:)/flow.U0, 'ks-', 'MarkerFaceColor','k','DisplayName', '$v''/U_\infty$');

uprime_vs_x = csvread('lyn_uprime_vs_x.csv');
vprime_vs_x = csvread('lyn_vprime_vs_x.csv');
plot(uprime_vs_x(:,1),uprime_vs_x(:,2), 'ko', 'DisplayName', 'Lyn (2000), $u''$');
plot(vprime_vs_x(:,1),vprime_vs_x(:,2), 'ko', 'DisplayName', 'Lyn (2000), $v''$');


pbaspect([4/3 1 1]);
ylabel('$u''/U_\infty, v''/U_\infty$', 'interpreter', 'latex', 'fontsize', font_size);
xlabel('$x_1/H$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca, 'TickLabelInterpreter', 'latex', 'fontsize', font_size);

%% plot mean square error from cross-validation
figure(fig_offset + 5);
clf;
x1b=e2b(x1vec);
x2b=e2b(x2vec);
%layout = tiledlayout(2,2);
max_error=0.1; % (mm^2/s^2)
error  = {uiuj_error_x1x2(:,:,1,1) + uiuj_error_x1x2(:,:,2,2) + uiuj_error_x1x2(:,:,3,3), ...
          mean(sum(ui_uncertainty_mean,4),3) + sum(noise_variance), ...
          uiuj_error_x1x3(:,:,1,1) + uiuj_error_x1x3(:,:,2,2) + uiuj_error_x1x3(:,:,3,3), ...
          uiuj_error_x2x3(:,:,1,1) + uiuj_error_x2x3(:,:,2,2) + uiuj_error_x2x3(:,:,3,3)};
axis1  = {x1b/flow.H, x1vec/flow.H, x1vec, x2vec};
axis2  = {x2b/flow.H, x2vec/flow.H, x3vec, x3vec};
xstr   = {'$x/H$', '$x/H$', '$y$ [mm]'};
ystr   = {'$y/H$', '$z/H$', '$z$ [mm]'};


for p = 1:2% : 3
    nexttile;
    imagesc(axis2{p}, axis1{p}, error{p}/flow.U0^2);
    axis equal tight xy;
    
    xlim(axis2{p}([1 end]));
    ylim(axis1{p}([1 end]));
    clim([0 1]*max_error);
    xlabel(xstr{p}, 'interpreter','latex','fontsize',font_size);
    ylabel(ystr{p}, 'interpreter','latex','fontsize',font_size);
    
    cb = colorbar;
    set([gca,cb],'ticklabelinterpreter','latex','fontsize',font_size);
    colormap(brewermap(64,'PuBu'))
    title(cb, '$\langle |\Delta u|^2 \rangle / U_\infty^2$', 'interpreter','latex','fontsize',font_size);
end
colormap parula;

%% plot mean square error over time
figure(fig_offset+6);
plot(sample_range, ui_mse_sample, '.-');
xlabel('Sample');
ylabel('Mean squaer error')
pbaspect([4/3 1 1]);

%% plot z-score pdf
figure(fig_offset+8);
clf;
plot(z_score_bins, normpdf(z_score_bins), 'k-', 'LineWidth', 1.5, 'DisplayName', '$\mathcal{N}(0,1)$');
hold on;
cmap=brewermap(6,'Dark2');
marker={'o-','s-','d-'};
for c = 1 : 3
    plot(z_score_bins, z_score_pdf(:,c), marker{c}, 'Color', cmap(dset_id,:));
end
xlabel('$z = \Delta u_i / \sigma_u$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$P(z)$', 'interpreter', 'latex', 'fontsize', font_size);

xlim([-4 4]);
set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
pbaspect([4/3 1 1]);

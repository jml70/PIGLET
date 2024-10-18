addpath([pwd '/../shenfun']);
makepath;

%% input parameters
src_dir         = 'L:\shenfun\Re180\';
simname         = 'Re180_128_192_192';
fig_dir         = './article/';
correl_pat      = '%s/downsample2x/noise1/CFC_50000_60000_500_WarmStart.mat';
eulerian_pat    = '%s/%s_correlation_lag000000.mat';

%correl_pat      = '%s/ReferenceChannelFlowCorrelation.mat';
font_size       = 20;
fig_offset      = 100;
x1plot          = -.92;

%% start pool
pool            = gcp('nocreate');      
if isempty(pool)
    pool        = parpool('Threads');
end

%% get simulation information from particle file
sim_file        = sprintf('%s/%s.h5', src_dir, simname);
fprintf('loading simulation from %s\n', sim_file);
info            = shenfun_read_parameters(sim_file);
flow            = info.flow;

%% load reference mean velocity
euler_file      = sprintf(eulerian_pat, src_dir, simname);
euler           = load(euler_file, 'x1vec', 'ui_mean');

%% load ChannelFlowCorrelation object
correl_file     = sprintf(correl_pat, src_dir);
if exist('correlation','var')==0
    fprintf('loading correlation from %s\n', correl_file);
    fs          = load(correl_file);
    correlation = fs.correlation;
else
    warning('using previously loaded correlation');
end
x1prime         = correlation.x1prime;
x1vec           = correlation.x1vec;
x2vec           = correlation.x2vec;
x3vec           = correlation.x3vec;
clear fs;

%% evaluate mean flow
x1fine          = x1vec;
x1fine          = sort([x1fine, 1/2*(x1fine(2:end)+x1fine(1:end-1))]);
x1fine          = sort([x1fine, 1/2*(x1fine(2:end)+x1fine(1:end-1))]);
x1fine          = sort([x1fine, 1/2*(x1fine(2:end)+x1fine(1:end-1))]);
[~,Ui_fit]      = correlation.reynolds([1;0;0]*x1vec, zeros(3,length(x1vec)));
[~,Ui_fine]     = correlation.reynolds([1;0;0]*x1fine, zeros(3,length(x1fine)));

Ui_ref          = interp1(euler.x1vec, euler.ui_mean, x1vec, 'spline', 0)';
Ui_ref_fine     = interp1(euler.x1vec, euler.ui_mean, x1fine, 'spline', 0)';

% report error in mean flow
Ui_res          = Ui_ref - Ui_fit;
Ui_res_std      = sqrt(trapz(x1vec, Ui_res.^2, 2)) / (x1vec(end) - x1vec(1));
fprintf('RMS error in velocity profile: %g\t%g\t%g\n', Ui_res_std/flow.u_tau);

return;
%% get correlation tensor
fprintf('interpolating correlation tensor... ')
[x1m,x2m,x3m]   = ndgrid(x1vec, x2vec, x3vec);
Rij_grid        = correlation.covarianceTensor([1;0;0]*x1vec, [x1m(:) x2m(:) x3m(:)]');
Rij_grid        = reshape(permute(Rij_grid, [2 4 1 3]), [correlation.n_x, 3, 3]);
fprintf('done\n');

%% get velocity variance
% estimate from single point statistics
uiuj_ref        = correlation.reynoldsStress([1;0;0]*x1vec);
% estimate from two point statistics
uiuj_mean       = zeros(correlation.n_x(1), 3, 3);
ix2_origin      = knnsearch(correlation.x2vec(:), 0, 'K', 1);
ix3_origin      = knnsearch(correlation.x3vec(:), 0, 'K', 1);

for ix1 = 1 : correlation.n_x(1)
    uiuj_mean(ix1,:,:) = squeeze(Rij_grid(ix1, ix1, ix2_origin, ix3_origin, :, :));
end

%% check: is variance zero at wall?
iwall           = find(x1prime == correlation.xwall);
fprintf('|Rij(-h,x,y,z)| = %g\n', norm(Rij_grid(iwall,:)));
fprintf('|Rij(x,-h,y,z)| = %g\n', norm(squeeze(Rij_grid(:,iwall,:)), 'fro') );

%% plot two point correlation at x2=x3=0
figure(fig_offset+2);
clf;
layout=tiledlayout(2,3,'TileSpacing','compact','Padding','compact');
for i = 1 : 3
    for j = i : 3
        nexttile;
        S=pcolor(x1vec, x1vec, Rij_grid(:,:,ix2_origin,ix3_origin,i,j) / flow.u_tau^2);
        set(S,'FaceColor','interp','EdgeColor','none')
        axis equal tight xy;
        titstr=sprintf('i=%d,j=%d',i,j);
        title(titstr,'interpreter','latex','fontsize',20);
        caxis([-1 1]*1);
        cb=colorbar;
        xlim([-1 0]);
        ylim([-1 0]);
        xlabel('$x_1$','interpreter','latex','fontsize',20);
        ylabel('$x_1''$','interpreter','latex','fontsize',20);
        set(gca,'TickLabelInterpreter','latex','fontsize',20);
    end
end
colormap redblue;

%% plot Reynolds stres
figure(fig_offset+3);
clf;
yplus = x1vec/flow.h;% (x1vec+flow.h)/flow.delta_nu;
% normal reynolds stresses
plot(yplus, uiuj_mean(:,1,1)/flow.u_tau^2, 'bx-', 'DisplayName', '$vv$');
hold on;
plot(yplus,  uiuj_ref(:,1,1)/flow.u_tau^2, 'b--', 'HandleVisibility', 'off')

plot(yplus, uiuj_mean(:,2,2)/flow.u_tau^2, 'rx-', 'DisplayName', '$uu$');
plot(yplus,  uiuj_ref(:,2,2)/flow.u_tau^2, 'r--', 'HandleVisibility', 'off')

plot(yplus, uiuj_mean(:,3,3)/flow.u_tau^2, 'gx-', 'DisplayName', '$ww$');
plot(yplus,  uiuj_ref(:,3,3)/flow.u_tau^2, 'g--', 'HandleVisibility', 'off')

% reynolds shear stress
plot(yplus, uiuj_mean(:,2,1)/flow.u_tau^2, 'kx-', 'DisplayName', '$uv$');
plot(yplus,  uiuj_ref(:,2,1)/flow.u_tau^2, 'k--', 'HandleVisibility', 'off')

%plot(x1vec, uiuj_mean(:,1,2)/flow.u_tau^2, 'ko-', 'DisplayName', '$vu$');

% spanwise stresses - should be zero
plot(yplus, uiuj_mean(:,2,3)/flow.u_tau^2, 'cx-', 'DisplayName', '$uw$');
plot(yplus, uiuj_mean(:,3,2)/flow.u_tau^2, 'mx-', 'DisplayName', '$wu$');
ylim([-1 8]);
%xlim([2 180]);
xlim([-1 0]);

pbaspect([4/3 1 1]);

xlabel('$y/h$', 'interpreter', 'latex', 'fontsize', 20);
ylabel('$\langle u_i u_j\rangle^+$', 'interpreter', 'latex', 'fontsize', 20);
set(gca,'ticklabelinterpreter','latex','fontsize',20);;
set(legend,'interpreter','latex','fontsize',20);

%% plot velocity covariance in wall-parallel plane
figure(fig_offset+4);
clf;
ix1             = knnsearch(x1vec(:), x1plot);
ix1p            = ix1;
i               = 2;
j               = 2;
clevel          = setdiff(-1 : 0.1 : 1, 0)*10;

Rij             = squeeze(Rij_grid(ix1p, ix1,:,:,i,j));
Rij             = Rij / flow.u_tau^2;

S = pcolor(correlation.x2vec, correlation.x3vec, Rij');
hold on;
contour(correlation.x2vec, correlation.x3vec, Rij', clevel, 'k', 'linewidth', 1);
set(S,'Edgecolor','none','facecolor','interp');
axis equal tight xy;
colorbar;
caxis(clevel([1 end]))
colormap redblue;
xlabel('$x/h$', 'interpreter', 'latex','fontsize',font_size);
ylabel('$z/h$', 'interpreter', 'latex','fontsize',font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);

%% plot streamwise wall normal correlation
figure(fig_offset+5);
clf;
Rij         = squeeze(Rij_grid(ix1p,:,:,ix3_origin,i,j)) / flow.u_tau^2;

S_plot      = pcolor(correlation.x2vec, correlation.x1vec, Rij);
hold on;
[C,h_contour]=contour(correlation.x2vec, correlation.x1vec, Rij, clevel);
[~,h0]=contour(correlation.x2vec, correlation.x1vec, Rij, [0 0]);

set(h_contour, 'Color', 'k', 'linewidth', 1, 'linestyle', '--')
set(h0,'color', 'k', 'linewidth', 1, 'linestyle', '-')
set(S_plot, 'EdgeColor', 'none', 'FaceColor', 'interp');
hold on;
plot(0, x1vec(ix1p), 'ko', 'MarkerFaceColor', 'k');

axis equal tight xy;
caxis(clevel([1 end]))
colormap redblue;
cb= colorbar;
titstr=sprintf('$R_{%d%d}^+(%.2f,x,y,0)$', i, j, x1vec(ix1p));
title(cb,titstr,'interpreter','latex','fontsize',font_size);
xlabel('$x/h$','interpreter','latex','fontsize',font_size);
ylabel('$y/h$','interpreter','latex','fontsize',font_size);
set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);

%% plot correlation in 3D
figure(fig_offset+6);
clf;

ix1p = knnsearch(x1vec(:), x1plot);
i    = 2;
j    = 2;
Ruv  = squeeze(Rij_grid(ix1p,:,:,:,i,j)) / flow.u_tau^2;

horigin = plot3(correlation.x1prime(ix1p), 0, 0, 'go', 'MarkerSize', 12, 'MarkerFaceColor', 'g');
hold on;

h_p = [];
clevel = setdiff(-8:8,0);
n_levels = length(clevel);
cmap = flip(brewermap(64, 'RdBu'));%redblue(n_levels);
colormap(cmap);

for n = []% 1 : n_levels
    hs = isosurfacend(correlation.x1vec, correlation.x2vec, correlation.x3vec, Ruv, clevel(n));
    p  = patch(hs);
    p.FaceColor = interp1(linspace(clevel(1),clevel(end),length(cmap)), cmap, clevel(n), 'linear');
    p.EdgeColor = 'none';
    %p.FaceAlpha = 0.2;
    h_p(n) = p;
    hold on;
end

ix2slice = 1 : 8 : length(correlation.x2vec);
ix3slice = 1 : 4 : length(correlation.x3vec);
for ix2 = ix2slice
    pedge = patch(correlation.x1vec([1 1 end end]), correlation.x2vec(ix2)*ones(1,4), correlation.x3vec(ix3slice([1 end end 1])), 'w');
    set(pedge,'FaceColor','none','EdgeColor','k');
end
h_slice_x = slicen(correlation.x1vec, correlation.x2vec, correlation.x3vec, Ruv, [], correlation.x2vec(ix2slice), []);
h_slice_z = slicen(correlation.x1vec, correlation.x2vec, correlation.x3vec, Ruv, [], [], 0);
set([h_slice_x; h_slice_z], 'edgecolor', 'none', 'facecolor', 'interp');
h_contour=contourslicen(correlation.x1vec, correlation.x2vec, correlation.x3vec, ...
    Ruv, [], correlation.x2vec(ix2slice), 0, ...
    clevel);
set(h_contour, 'facecolor', 'none', 'edgecolor', 'k', 'linewidth', 1.5);

axis equal tight xy;
caxis(clevel([1 end]));
colormap(cmap);
cb=colorbar;
xlim(correlation.x1vec([1 end]));
ylim(correlation.x2vec([1 end]));
zlim(correlation.x3vec([1 end]));
box on;
ylabel('$x/h$', 'interpreter', 'latex', 'fontsize', font_size);
xlabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
zlabel('$z/h$', 'interpreter', 'latex', 'fontsize', font_size);
title(cb,'$R_{uu}^+$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
view(40, -60);
camup([1 0 0]);
set(gcf,'color','w')
set(cb,'location','west')
set(cb,'TickLabelInterpreter','latex')

%% plot fit to mean flow
figure(1);
clf;
yplus = (x1vec+flow.h)/flow.delta_nu;
yfine = (x1fine+flow.h)/flow.delta_nu;

h = semilogx(yfine, Ui_fine(2,:)/flow.u_tau, 'k+--', ...
    'MarkerSize', 8, ...
    'MarkerIndices', find(ismember(yfine, yplus)),...
    'DisplayName', 'Fit', ...
    'LineWidth', 1.5);

xlim([1 180]);
xlabel('$y^+$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$U^+$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex', 'fontsize', font_size);
pbaspect([4/3 1 1]);
set(gca,'fontsize',font_size);
set(legend,'fontsize',font_size,'interpreter','latex','location','northwest');
set(gcf,'filename', [fig_dir '/TCF_U_profile.fig']);

%% plot error in mean flow
figure(2);
clf;
h = semilogx(yplus, (Ui_fit(2,:) - Ui_ref(2,:))/flow.u_tau, 'k+', ...
    'MarkerSize', 8, ...
    'DisplayName', correl_file, ...
    'LineWidth', 1.5);
xlim([1 180]);
ylim([-0.1 0.1]);

xlabel('$y^+$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$\Delta U^+$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex', 'fontsize', font_size);
pbaspect([4/3 1 1]);
set(gca,'fontsize',font_size);
set(legend,'fontsize',font_size,'interpreter','latex','location','northwest');
set(gcf,'filename', [fig_dir '/TCF_U_profile_error.fig']);

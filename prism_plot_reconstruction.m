addpath([pwd '/../misc/']);
addpath(genpath([fileparts(mfilename('fullpath')) '/core']));

%% input parameters
src_dir             = 'L:\ptvdata\Project_FlowMaster_250729_081330 John STB tracks\';
recon_pat           = '%s/%s/../../t%05d/VIC+/B00001.mat';
%recon_pat           = '%s/%s/t%05d.mat';
dset                = 'ds10/test100/epoch3/';

sampleid            = 1;

font_size           = 28;
fig_offset          = 200;
b_plot_uncertainty  = 0;

origin              = [0 -250 0];

%% create flow object
flow.U0             = 150; % freestream velocity, mm/s
flow.nu             = 1; % kinematic viscosity, mm^2/s
flow.H              = 50; % prism height, mm
H=flow.H;
%% load reconstruction
src_file            = sprintf(recon_pat, src_dir, dset, sampleid);
fprintf('loading reconstruction from %s\n', src_file);
ds                  = load(src_file);
x1vec               = ds.x1vec;
x2vec               = ds.x2vec;
x3vec               = ds.x3vec;
xp                  = ds.xp{1};
up                  = ds.up{1};
domain_lim          = ds.domain_lim;
ui_recon            = ds.ui_recon;
ui_uncertainty      = ds.ui_uncertainty;
x_cross             = ds.x_cross;
u_cross_ref         = ds.u_cross_ref;
u_cross_recon       = ds.u_cross_recon;

n_p_recon           = size(xp,2);
n_p_cross           = size(x_cross,2);

n_grid              = [length(x1vec) length(x2vec) length(x3vec)];
[x1m,x2m,x3m]       = ndgrid(x1vec,x2vec,x3vec);

%% evaluate cross-validation error
u_cross_error       = u_cross_recon - u_cross_ref;
u_cross_mse         = mean(u_cross_error.^2,2);
u_cross_rmse        = sqrt(u_cross_mse);
fprintf('mean error:      %6.3e %6.3e %6.3e mm^2/s^2\n', u_cross_mse)
fprintf('mean error:      %6.1f %6.1f %6.1f mm/s rms\n', u_cross_rmse)

%% evaluate velocity gradients
V               = struct('winCtrsX', x1vec, 'winCtrsY', x2vec, 'winCtrsZ', x3vec, ...
    'ux', ui_recon(:,:,:,1), 'uy', ui_recon(:,:,:,2), 'uz', ui_recon(:,:,:,3));
V               = gradient_fun(V, @gradient_o2, {'QA', 'QW'});
                    
%% display reconstruction in 3D
xp_sel  = ds.xp{1};
up_sel  = ds.up{1};
scale   = 0.05;
c       = 1;

figure(fig_offset+10);
clf;
plot3(xp_sel(1,:), xp_sel(2,:), xp_sel(3,:), 'ko', 'markerfacecolor', 'k', 'markersize', 4);
hold on;
quiver3sc(xp_sel(1,:), xp_sel(2,:), xp_sel(3,:), ...
    up_sel(1,:), up_sel(2,:), up_sel(3,:), scale, 'k-');

h_slice = slicen(x1vec, x2vec, x3vec, ui_recon(:,:,:,c), x1vec([1 end]), x2vec(end), x3vec(end));
set(h_slice, 'EdgeColor', 'k', 'FaceColor', 'interp');

axis equal xy;
xlim(x1vec([1 end])/H);
ylim(x2vec([1 end])/H);
zlim(x3vec([1 end])/H);
view(30,-60);
camup([1 0 0]);
box on;
xlabel('$x$ [mm]', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$y$ [mm]', 'interpreter', 'latex', 'fontsize', font_size);
zlabel('$z$ [mm]', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
cb=colorbar;
colormap(redblue);
title(cb,'$v/U_b$', 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);

%% display slice in 2D
figure(fig_offset+11);
clf;
c       = 1;
scale   =.001;
ix3     = round(length(x3vec)/2);
bg      = ui_recon(:,:,ix3,c)/flow.U0;
%bg=squeeze(V.omega(3,:,:,ix3));%
% background
h = pcolor((x2vec-origin(2))/flow.H, (x1vec-origin(1))/flow.H, bg);
set(h,'edgecolor', 'none', 'FaceColor', 'interp');
hold on;
% reconstructed vectors
quiversc((x2m(:,:,ix3)-origin(2))/flow.H, (x1m(:,:,ix3)-origin(1))/flow.H, ...
    ui_recon(:,:,ix3,2), ui_recon(:,:,ix3,1), scale, 'k');
% data points
rng = (xp_sel(3,:)<x3vec(ix3+1)) & (xp_sel(3,:)>x3vec(ix3-1));
plot((xp_sel(2,rng)-origin(2))/flow.H, (xp_sel(1,rng)-origin(1))/flow.H, 'ko', 'markerfacecolor', 'k', 'markersize', 8);
%quiversc(xp_sel(2,:), xp_sel(1,:), up_sel(2,:), up_sel(1,:), scale, 'r');

axis equal tight xy;
cb=colorbar;
colormap(redblue);
xlim((x2vec([1 end])-origin(2))/flow.H);
%ylim((x1vec([1 end])-origin(1))/flow.H);
ylim([-1 1]*1.74)
%caxis([0 180]);
clim([-1 1]);
colormap(flip(brewermap(64,'RdBu')));
title(cb,'$v/U_\infty$', 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
%colormap(brewermap(64,'PuBu'))

ylabel('$y/H$', 'interpreter', 'latex', 'fontsize', font_size);
xlabel('$x/H$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);


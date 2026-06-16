addpath([pwd '/../../']);
makepath;

%% input parameters
dataset             = 'vic';
src_dir             = 'L:\ptvdata\SquarePrism\';
if strcmp(dataset,'vic')
    recon_pat       = '%s/%s/t%05d/VIC/B00001.mat';
    dset            = 'DS10_FP10';
    fig_offset      = 100;
    maybeclf        = @() gcf;
elseif strcmp(dataset, 'tcf')
    recon_pat       = '%s/%s/t%05d.mat';
    dset            = 'ds50_tstep18/epoch0/';
    fig_offset      = 110;
    maybeclf        = @() glf;
elseif strcmp(dataset, 'gpr')
    recon_pat       = '%s/%s/t%05d-nonlin.mat';
    dset            = 'DS10_FP10/120L25/epoch5/';
    fig_offset      = 100;
    maybeclf        = @() glf;
end

sampleid            = 3;

font_size           = 20;
b_plot_uncertainty  = 0;

origin              = [-13.0281 0 0]; % shift of origin

%% create flow object
flow.U0             = 150; % freestream velocity, mm/s
flow.nu             = 1; % kinematic viscosity, mm^2/s
flow.H              = 50; % prism height, mm
H=flow.H;
%% load reconstruction
src_file            = sprintf(recon_pat, src_dir, dset, sampleid);
fprintf('loading reconstruction from %s\n', src_file);
ds                  = load(src_file);

if ~isfield(ds,'velNoiseVariance')
    ds.velNoiseVariance=ds.noiseVariance;
end

if strcmpi(dataset,'vic')
    % hack to make same 
    ds.x2vec = ds.x2vec(1:end-1);
    ds.ui_recon = ds.ui_recon(:,1:end-1,:,:);
    ds.ui_uncertainty = ds.ui_uncertainty(:,1:end-1,:,:);
end

% shift origin
ds.x1vec=ds.x1vec-origin(1);
ds.x2vec=ds.x2vec-origin(2);
ds.x3vec=ds.x3vec-origin(3);
ds.xp{1} = ds.xp{1}-origin(:);
ds.xp_ref{1} = ds.xp_ref{1}-origin(:);
ds.x_cross = ds.x_cross - origin(:);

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
u_cross_uncertainty = ds.u_cross_uncertainty + ds.velNoiseVariance;

n_p_recon           = size(xp,2);
n_p_cross           = size(x_cross,2);

n_grid              = [length(x1vec) length(x2vec) length(x3vec)];
[x1m,x2m,x3m]       = ndgrid(x1vec,x2vec,x3vec);


mm_per_vx           = ds.domain(1)/ds.domain_vx(1);
dt                  = ds.dt;


%% evaluate cross-validation error
u_cross_error       = u_cross_recon - u_cross_ref;
z_cross             = u_cross_error ./ sqrt(u_cross_uncertainty);
u_cross_mse         = mean(u_cross_error.^2,2);
u_cross_rmse        = sqrt(u_cross_mse);
z_cross_ms          = mean(z_cross.^2, 2);
ui_uncertainty_vav  = squeeze(mean(ui_uncertainty, [1 2 3]));
u_cross_rmse_vx     = u_cross_rmse * dt / mm_per_vx;
fprintf('mean cv error:        %6.2f %6.2f %6.2f mm/s rms\n', u_cross_rmse);
fprintf('                      %6.3f %6.3f %6.3f voxel rms\n', u_cross_rmse_vx);

fprintf('model noise std:      %6.1f %6.1f %6.1f mm^2/s^2\n', sqrt(ds.velNoiseVariance));
fprintf('\n');
fprintf('mean square cv error: %6.1f %6.1f %6.1f mm^2/s^2\n', u_cross_mse)
fprintf('mean cv uncertainty:  %6.1f %6.1f %6.1f mm^2/s^2\n', mean(u_cross_uncertainty,2));
fprintf('model noise var:      %6.1f %6.1f %6.1f mm^2/s^2\n', ds.velNoiseVariance);
fprintf('mean vel uncertainty: %6.1f %6.1f %6.1f mm^2/s^2\n', ui_uncertainty_vav);
fprintf('mean square z-score:  %6.2f %6.2f %6.2f\n', z_cross_ms);

if isfield(ds,'options')
    %disp(ds.options);
end

%% evaluate velocity gradients
V               = struct('winCtrsX', x1vec, 'winCtrsY', x2vec, 'winCtrsZ', x3vec, ...
    'ux', ui_recon(:,:,:,1), 'uy', ui_recon(:,:,:,2), 'uz', ui_recon(:,:,:,3));
V               = gradient_fun(V, @gradient_o2, {'QA', 'QW'});
                    
%% display reconstruction in 3D
xp_sel  = ds.xp{1};
up_sel  = ds.up{1};
scale   = 0.001;
c       = 1;
showsurf= 1;
showvec = 0;
showcv  = 0;

enst    = squeeze(sum(V.omega.^2,1));
w_hat   = sqrt(enst) * flow.H / flow.U0;
Q_hat   = V.QA / (flow.U0/flow.H)^2;
u_hat   = ui_recon(:,:,:,c)/flow.U0;
%u_hat   = squeeze(V.omega(3,:,:,:))*flow.H/flow.U0;

figure(fig_offset+10);
maybeclf;
nexttile;
%clf;

%layout=tiledlayout(1,1,'TileSpacing','Compact','Padding','compact');
%nexttile;

% prism
% Define cuboid half-dimensions
hx = 0.5;  % half-width in x
hy = 0.5;  % half-width in y
hz = 1.0;  % half-depth in z

% Corner points of cuboid
X = [-hx -hx -hx -hx  hx  hx  hx  hx];
Y = [-hy -hy  hy  hy -hy -hy  hy  hy];
Z = [-hz  hz -hz  hz -hz  hz -hz  hz];

% Faces as sets of 4 vertices
faces = [1 3 4 2;   % -x face
         5 6 8 7;   % +x face
         1 2 6 5;   % -y face
         3 7 8 4;   % +y face
         1 5 7 3;   % -z face
         2 4 8 6];  % +z face

% Plot cuboid
patch('Vertices',[X' Y' Z'],'Faces',faces, ...
      'FaceColor',[1 1 1]*0.2, 'EdgeColor','k');
hold on;
% plot flow
for p0 = [1.8 0 -0.37; .9 0 -0.37; -.9 0 -0.37; -1.8 0 -0.37]'
    mArrow3(p0, p0 + [0 .7 0]', 'Color', 'k', 'stemWidth', 0.05, 'tipWidth', 0.1);
end

if showvec
    plot3(xp_sel(1,:)/flow.H, xp_sel(2,:)/flow.H, xp_sel(3,:)/flow.H, 'ko', 'markerfacecolor', 'k', 'markersize', 4);
    hold on;
    quiver3sc(xp_sel(1,:)/flow.H, xp_sel(2,:)/flow.H, xp_sel(3,:)/flow.H, ...
        up_sel(1,:), up_sel(2,:), up_sel(3,:), scale, 'k-');
end

h_slice = slicen(x1vec/flow.H, x2vec/flow.H, x3vec/flow.H, u_hat, x1vec([1])/flow.H, x2vec([end])/flow.H, x3vec([end])/flow.H);
set(h_slice, 'EdgeColor', 'none', 'FaceColor', 'interp');
box on;
P1 = patch(x1vec([1 end end 1])/flow.H, x2vec([1 1 end end])/flow.H, x3vec([end end end end])/flow.H, 'w');
P2 = patch(x1vec([1 1 1 1])/flow.H, x2vec([1 end end 1])/flow.H, x3vec([1 1 end end])/flow.H, 'w');
P3 = patch(x1vec([1 end end 1])/flow.H, x2vec([end end end end])/flow.H, x3vec([1 1 end end])/flow.H, 'w');
set([P1 P2 P3], 'EdgeColor', 'k', 'FaceColor', 'none', 'LineWidth', 2);

if showcv
    plot3(ds.xp{1}(1,:)/flow.H, ds.xp{1}(2,:)/flow.H, ds.xp{1}(3,:)/flow.H, 'ko','markerfacecolor','k','markersize',4);
    %plot3(ds.xp_ref{1}(1,:)/flow.H, ds.xp_ref{1}(2,:)/flow.H, ds.xp_ref{1}(3,:)/flow.H, 'ro','markerfacecolor','r','markersize',4);
end

if showsurf
    c_field = Q_hat;
    c_levels= [.6];%[.2 .5]* enst_max;
    h_surf  = [];
    for n = 1 : length(c_levels)
        fv      = isosurfacend(x1m/flow.H, x2m/flow.H, x3m/flow.H, c_field, c_levels(n));
        fv_caps = isocapsnd(x1m/flow.H, x2m/flow.H, x3m/flow.H, c_field, c_levels(n));
        n_verts = size(fv.vertices,1);
        nc      = isocolorsnd(x1m/flow.H, x2m/flow.H, x3m/flow.H, u_hat, fv.vertices);
        h_surf(n) = patch(fv, 'FaceColor', [1 1 1]*.8, ...
            'EdgeColor', 'none', ...
            'FaceVertexCData', nc);
        patch(fv_caps, 'EdgeColor', 'none', 'FaceColor', [.2 .2 .2]);
    end
end
axis equal xy;
xlim(x1vec([1 end])/flow.H);
ylim([-0.5 x2vec(end)/flow.H]);
%ylim(x2vec([1 end])/flow.H);
zlim(x3vec([1 end])/flow.H);
view(30,-60);
camup([1 0 0]);
box on;
xl = xlabel('$x/H$', 'interpreter', 'latex', 'fontsize', font_size);
yl = ylabel('$y/H$', 'interpreter', 'latex', 'fontsize', font_size);
zl = zlabel('$z/H$', 'interpreter', 'latex', 'fontsize', font_size);
%set(xl, 'Position', get(xl, 'Position')+[.25 0 0]);
set(yl, 'Position', get(yl, 'Position')+[0 1 0]);
set(zl, 'Position', get(zl, 'Position')+[0 -0.25 0]);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
cb=colorbar;
colormap(flip(brewermap(64,'RdBu')));
title(cb,'$v/U_b$', 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
clim([-1 1]*.8);

set(gca,'ytick',3:8,'xtick',-2:0.5:2,'ztick',-1:.5:0)
set(cb,'Location','eastoutside','ytick',-.8:.4:.8)
titstr=sprintf('(%c)', 'a' + tilenum(gca)-1);
title(titstr,'interpreter','latex','fontsize',font_size)
camlight;
lighting gouraud;
return;

%% display slice in 2D
figure(fig_offset+11);
maybeclf;
nexttile;

xp_sel  = ds.xp{1};
up_sel  = ds.up{1};
c       = 1;
scale   = 10e-4;
skip    = 2;
ix3     = round(length(x3vec)/2);
%bg      = ui_recon(:,:,ix3,c)/flow.U0;
%bg       = squeeze(V.QA(:,:,ix3)) / (flow.U0 / flow.H)^2;%
%bg      = ds.p_recon(:,:,ix3) / (0.5 * (flow.U0)^2);
bg      = squeeze(V.omega(3,:,:,ix3)) / (flow.U0 / flow.H);%
% background
h = pcolor(x2vec/flow.H, x1vec/flow.H, bg);
set(h,'edgecolor', 'none', 'FaceColor', 'interp');
hold on;
% reconstructed vectors
quiversc(x2m(1:skip:end,1:skip:end,ix3)/flow.H, x1m(1:skip:end,1:skip:end,ix3)/flow.H, ...
    ui_recon(1:skip:end,1:skip:end,ix3,2), ui_recon(1:skip:end,1:skip:end,ix3,1), scale, 'k');

% velocity data points
hold on;
rng = (xp_sel(3,:)<x3vec(ix3+1)) & (xp_sel(3,:)>x3vec(ix3-1));
plot(xp_sel(2,rng)/flow.H, xp_sel(1,rng)/flow.H, 'ko', 'markerfacecolor', 'k', 'markersize', 3);
% quiversc(ds.xp{1}(2,rng)/flow.H, ds.xp{1}(1,rng)/flow.H, ...
%    ds.up{1}(2,rng), ds.up{1}(1,rng), scale, 'r');

%quiversc(ds.xp{1}(2,rng)/flow.H, ds.xp{1}(1,rng)/flow.H, ...
%    ds.ap{1}(2,rng), ds.ap{1}(1,rng), scale, 'r');
%quiversc(ds.xp{1}(2,rng)/flow.H, ds.xp{1}(1,rng)/flow.H, ...
%    ds.ap_recon(2,rng), ds.ap_recon(1,rng), scale*2, 'k');

axis equal tight xy;
cb=colorbar;
colormap(redblue);
xlim((x2vec([1 end])-origin(2))/flow.H);
%ylim((x1vec([1 end])-origin(1))/flow.H);
%ylim([-1 1]*1.74)
%caxis([0 180]);
clim([-1 1]*4);
colormap(flip(brewermap(64,'RdBu')));
%title(cb,'$v/U_\infty$', 'interpreter', 'latex', 'fontsize', font_size);
title(cb,'$\omega_3 H/U_\infty$', 'interpreter', 'latex', 'fontsize', font_size);
%title(cb,'$p/{\rho U_0^2}$', 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
%colormap(brewermap(64,'PuBu'))

ylabel('$x_2/H$', 'interpreter', 'latex', 'fontsize', font_size);
xlabel('$x_1/H$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);

return;

%% extrapolate
fprintf('extrapolating velocity field...\n')
[x1e,x2e,x3e] = ndgrid(gpmodel.x1vec, gpmodel.x2vec, gpmodel.x3vec);
x_extrap = [x1e(:) x2e(:) x3e(:)]';
u_extrap = gpmodel.designMatrixProduct(ds.weights, x_extrap);
u_extrap = reshape(u_extrap', [gpmodel.n_x 3]);

%% display slice in 2D
figure(fig_offset+11);
clf;
nexttile;

xp_sel  = ds.xp{1};
up_sel  = ds.up{1};
c       = 1;
scale   = 1e-3;
skip    = 2;
ix3     = round(length(x3vec)/2);
bg      = u_extrap(:,:,ix3,1) / flow.U0;
% background
h       = pcolor(gpmodel.x2vec/flow.H, gpmodel.x1vec/flow.H, bg);
set(h,'edgecolor', 'none', 'FaceColor', 'interp');
hold on;
% reconstructed vectors

quiversc(x2e(1:skip:end,1:skip:end,ix3)/flow.H, x1e(1:skip:end,1:skip:end,ix3)/flow.H, ...
    u_extrap(1:skip:end,1:skip:end,ix3,2), u_extrap(1:skip:end,1:skip:end,ix3,1), scale, 'k');
% data points
rng = (xp_sel(3,:)<x3vec(ix3+1)) & (xp_sel(3,:)>x3vec(ix3-1));
%plot((xp_sel(2,rng)-origin(2))/flow.H, (xp_sel(1,rng)-origin(1))/flow.H, 'ko', 'markerfacecolor', 'k', 'markersize', 6);
quiversc(ds.xp{1}(2,rng)/flow.H, ds.xp{1}(1,rng)/flow.H, ...
    ds.up{1}(2,rng), ds.up{1}(1,rng), scale, 'k');

axis equal tight xy;
cb=colorbar;
colormap(redblue);
xlim(gpmodel.x2vec([1 end])/flow.H);
ylim(gpmodel.x1vec([1 end])/flow.H);
clim([-1 1]*1);
colormap(flip(brewermap(64,'RdBu')));
title(cb,'$v/U_\infty$', 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
colormap(flip(brewermap(64,'RdBu')))

ylabel('$x_2/H$', 'interpreter', 'latex', 'fontsize', font_size);
xlabel('$x_1/H$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);


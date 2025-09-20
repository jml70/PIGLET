addpath([pwd '/../misc/']);
addpath(genpath([fileparts(mfilename('fullpath')) '/core']));

%% input parameters
src_dir             = 'L:\shenfun\Re180\';
simname             = 'Re180_128_192_192';
%recon_pat           = '%s/downsample%dx/noise1/t%06d/reference/s%04d-ufc.mat';
%recon_pat           = '%s/downsample%dx/t%06d/noise1/s%04d/B00001.mat';
%recon_pat           = '%s/downsample%dx/t%06d/noise0/s%04d-uniform.mat';
recon_pat           = '%s/downsample%dx/noise1/360u/epoch5/t%06d/s%04d-yolo.mat';
%recon_pat           = '%s/downsample%dx/empirical/t%06d/s%04d-uncertainty.mat';

downsample          = 32;
tstep               = 50000;
sampleid            = 1;%46;26;41;46;72;

font_size           = 28;
fig_offset          = 200;

b_plot_uncertainty  = 1;

%% load reconstruction
src_file            = sprintf(recon_pat, src_dir, downsample, tstep, sampleid);
fprintf('loading reconstruction from %s\n', src_file);
fs                  = load(src_file);
x1ref               = fs.x1ref;
x2ref               = fs.x2ref;
x3ref               = fs.x3ref;
xp                  = fs.xp{1};
up                  = fs.up{1};
flow                = fs.flow;
domain_lim          = fs.domain_lim;
%fprintf('used %s\n', fs.correl_file);

if isfield(fs, 'ui_uncertainty')
    ui_uncertainty  = fs.ui_uncertainty;
else
    ui_uncertainty  = nan(size(fs.ui_recon));
end

if ~isfield(fs, 'x1vec')
    x1vec=linspace(-1,0,length(x1ref));
    x2vec=x2ref;
    x3vec=x3ref;
else
    x1vec           = fs.x1vec;
    x2vec           = fs.x2vec;
    x3vec           = fs.x3vec;
end

n_p_recon           = size(xp,2);
n_grid              = [length(x1vec) length(x2vec) length(x3vec)];
[x1m,x2m,x3m]       = ndgrid(x1vec,x2vec,x3vec);

if isfield(fs, 'ui_recon')
    ui_recon        = fs.ui_recon;
else
    ui_recon        = zeros([n_grid 3]);
end

%% interpolate reference
ui_ref              = zeros([n_grid 3]);
for c = 1 : 3
    ui_ref(:,:,:,c) = interpn(x1ref, x2ref, x3ref, fs.ui_ref(:,:,:,c), x1m, x2m, x3m, 'spline');
end
ui_error            = ui_recon-ui_ref;
ui_error_profile    = squeeze(sqrt(mean(ui_error.^2,[2 3])));
ui_error_vav        = squeeze(mean(ui_error.^2,[1 2 3]));
ui_uncert_vav       = squeeze(mean(ui_uncertainty,[1 2 3]));
fprintf('mean error:      %6.3e %6.3e %6.3e\n', ui_error_vav)
fprintf('mean uncertainty:%6.3e %6.3e %6.3e\n', ui_uncert_vav);

%% evaluate velocity gradients
V               = struct('winCtrsX', x1vec, 'winCtrsY', x2vec, 'winCtrsZ', x3vec, ...
    'ux', ui_recon(:,:,:,1), 'uy', ui_recon(:,:,:,2), 'uz', ui_recon(:,:,:,3));
Vref            = struct('winCtrsX', x1vec, 'winCtrsY', x2vec, 'winCtrsZ', x3vec, ...
    'ux', ui_ref(:,:,:,1), 'uy', ui_ref(:,:,:,2), 'uz', ui_ref(:,:,:,3));

V               = gradient_fun(V, @gradient_o2, {'QA', 'QW'});
Vref            = gradient_fun(Vref, @gradient_o2, {'QA', 'QW'});
                    
%% display reconstruction in 3D
figure(fig_offset+1);
clf;
%layout=tiledlayout(1,2);
nexttile;
rng         = 1:min(2000,n_p_recon);
c           = 1;
showslice   = true; % show slice
showslicevec= true;
showpart    = false; % show particle cloud with vectors
showpartvec = false;
showsurf    = true; % show isosurfaces
r1slice     = [];%knnsearch(x1vec(:), -0.5);
r2slice     = 3:8:n_grid(2);
r3slice     = [n_grid(3)];

Vplot       = V;
%u_hat       = Vplot.ux / flow.u_tau;
u_hat       = ui_error(:,:,:,1)/flow.u_tau;
omega_hat   = squeeze(Vplot.omega(c,:,:,:)) * flow.tau_nu;
enst_hat    = Vplot.QA*4 * flow.tau_nu^2;
c_lim       = [-1 1]*1.5;%[0 1.2];
cmap        = brewermap(64,'RdBu');1-inferno;%

colormap(gca, cmap);
clim(c_lim);
hold on;

if showpart
    %h_scat = scatter3(xp(1,rng), xp(2,rng), xp(3,rng), 12*ones(size(rng)), up(c,rng)/flow.u_tau);
    %set(h_scat,'MarkerFaceColor','flat');
    mcolor=[0 0 0]*.8;
    h_scat = plot3(xp(1,rng), xp(2,rng), xp(3,rng), 'o', 'color', mcolor, 'markerfacecolor', mcolor, 'markersize', 4);    
    scale=0.05;
    if showpartvec
        hquiv = quiver3(xp(1,rng), xp(2,rng), xp(3,rng), ...
            up(1,rng)*scale, up(2,rng)*scale, up(3,rng)*scale, 0, 'k');
        set(hquiv, 'LineWidth', 1)
    end
    %scale=3e-3;
    %quiverC3D(xp(1,rng), xp(2,rng), xp(3,rng), ...
    %    up(1,rng)/flow.u_tau, up(2,rng)/flow.u_tau, up(3,rng)/flow.u_tau, scale, 'CLim', c_lim, 'LineWidth', 1);
end

% slice of velocity field
if showslice
    h_slice = slicen(x1vec, x2vec, x3vec, u_hat, x1vec(r1slice), x2vec(r2slice), x3vec(r3slice));
    set(h_slice, 'EdgeColor', 'none', 'FaceColor', 'interp');
end

% vectors on velocity field slices
if showslicevec
    % slices in x-z plane
    r1=1:1:n_grid(1);
    r2=r2slice;
    r3=1:1:n_grid(3);
    scale=.25;
    hquiv_xz = quiver3(x1m(r1,r2,r3),x2m(r1,r2,r3),x3m(r1,r2,r3),...
        scale*Vplot.ux(r1,r2,r3), 0*Vplot.uy(r1,r2,r3), scale*Vplot.uz(r1,r2,r3), ...
        0, 'k');
    % slices in x-y plane
    scale=.05;
    r1=1:1:n_grid(1);
    r2=1:1:n_grid(2);
    r3=r3slice;
    hquiv_xy = quiver3(x1m(r1,r2,r3),x2m(r1,r2,r3),x3m(r1,r2,r3),...
        scale*Vplot.ux(r1,r2,r3), scale*Vplot.uy(r1,r2,r3), 0*Vplot.uz(r1,r2,r3), ...
        0, 'k');
    %
    set([hquiv_xy, hquiv_xz],'LineWidth',1);
end

if showsurf
    enst_max  = max(enst_hat, [], 'all');  
    enst_levels= [.03];%[.2 .5]* enst_max;
    h_surf  = [];
    for n = 1 : length(enst_levels)
        fv      = isosurfacend(x1m, x2m, x3m, enst_hat, enst_levels(n));
        fv_caps = isocapsnd(x1m, x2m, x3m, enst_hat, enst_levels(n));
        n_verts = size(fv.vertices,1);
        nc      = isocolorsnd(x1m, x2m, x3m, u_hat, fv.vertices);
        h_surf(n) = patch(fv, 'FaceColor', 'interp', ...
            'EdgeColor', 'none', ...
            'FaceVertexCData', nc);
        patch(fv_caps, 'EdgeColor', 'none', 'FaceColor', [.2 .2 .2]);
    end
end

% wall boundary patch
patch(domain_lim(1,[1 1 1 1]), domain_lim([1 1 2 2],2), domain_lim([1 2 2 1],3), [1 1 1]*.5)
%patch(domain_lim(1,[1 1 2 2]), domain_lim([1 2 2 1],2), domain_lim([2 2 2 2],3), [1 1 1]*.5)


axis equal xy;
axis(domain_lim(:))
clim(c_lim);

view(40,-60);
%view(90,-90);
camup([1 0 0]);
box on;
xlabel('$x_2/h$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$x_1/h$', 'interpreter', 'latex', 'fontsize', font_size);
zlabel('$x_3/h$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);


%cmap        = redblue;% brewermap(64, 'PRGn');

cb=colorbar;
title(cb,'$v^+$', 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
set(gcf,'color','w');

camlight headlight;
%camlight(30,-60)
lighting gouraud;

exportgraphics(gcf, 'ukfluids/tcf_particles.png', 'Resolution', 300);

%% plot error profile
figure(fig_offset+3);
clf;
plot(x1vec, ui_error_profile, '-');%.^2/flow.u_tau^2, '-');
hold on;
set(gca,'ColorOrderIndex',1)
if b_plot_uncertainty
    plot(x1vec, squeeze(mean(fs.ui_uncertainty,[2 3])).^0.5, '--');
end
set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
xlabel('$y/h$','interpreter','latex','fontsize',font_size);
ylabel('RMSE $\langle\Delta u^2\rangle^{1/2}/U_b$','interpreter','latex','fontsize',font_size);
%set(gca,'yscale','log');
%ylim([1e-3 1e0]);
%xlim([-1 0]);

%% display slice in 2D
if b_plot_uncertainty
    figure(fig_offset+2);
    clf;
    c = 2;
    ix3=floor(length(x3vec)/2);
    
    bg = sum(fs.ui_uncertainty(:,:,ix3,:),4);
    bg = sqrt(max(0,bg));
    ui_uncertainty_vav = 3*mean(fs.ui_uncertainty,'all');
    
    % background
    h = pcolor(x2vec, x1vec, bg);
    set(h,'edgecolor', 'none', 'FaceColor', 'interp');
    hold on;
    % reconstructed vectors
    %quiver(x2m(:,:,ix3), x1m(:,:,ix3), ui_recon(:,:,ix3,2), ui_recon(:,:,ix3,1), 'r-');
    % reference vectors
    %quiver(x2m(:,:,ix3), x1m(:,:,ix3), ui_ref(:,:,ix3,2), ui_ref(:,:,ix3,1), 'k-');
    % data points
    rng = xp(3,:)>x3vec(ix3-1) & xp(3,:) < x3vec(ix3+1);
    plot(xp(2,rng), xp(1,rng), 'ko', 'markerfacecolor', 'k', 'markersize', 4);
    
    axis equal tight xy;
    cb=colorbar;
    cmap=brewermap(64,'PuBu');
    %caxis([0 sqrt(ui_uncertainty_vav)*2])
    colormap(cmap);
    ylim(domain_lim(:,1));
    xlim(domain_lim(:,2));
    title(cb,'$\sigma_u/U_b$', 'interpreter', 'latex', 'fontsize', font_size);
    set(cb,'TickLabelInterpreter','latex','fontsize',font_size);

    ylabel('$x_2/h$', 'interpreter', 'latex', 'fontsize', font_size);
    xlabel('$x_1/h$', 'interpreter', 'latex', 'fontsize', font_size);
    title('Uncertainty', 'interpreter', 'latex', 'fontsize', font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    set(gcf,'color','w');
    
end


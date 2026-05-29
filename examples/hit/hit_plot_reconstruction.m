%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Example script to plot velocity field reconstructions of Homogeneous
% Isotropic Turbulence

addpath([pwd '/../../']);
addpath([pwd '/../../../misc']);

makepath;

%% input parameters
src_dir             = 'L:\turtle\p512_decay';
src_pat             = '%s/bigbox%dx/t%06d/noise1/s%04d-linear128-2000.mat';
%src_pat             = '%s/downsample%dx/t%06d/noise1/s%04d-homo192.mat';
%src_pat             = '%s/downsample%dx/t%06d/noise3/s%04d-uncertainty.mat';
%src_pat           = '%s/downsample%dx/t%06d/noise3/s%04d/B00001.mat';

downsample          = 2;
timestep            = 16416;
sampleid            = 1;

font_size           = 28;
fig_offset          = 40;
b_plot_uncertainty  = 0;

%% load reconstruction
src_file            = sprintf(src_pat, src_dir, downsample, timestep, sampleid);
fprintf('------------------------------------------------------------------\n');
fprintf('loading reconstruction from %s\n', src_file);
ds                  = load(src_file);
ds.p_recon          = 1e-3*ds.p_recon;% fix pressure
% set datum for pressure
ds.p_recon          = ds.p_recon - mean(ds.p_recon,'all');%ds.p_recon(64,64,64);
ds.p_ref            = ds.p_ref   - mean(ds.p_ref,'all');%ds.p_ref(64,64,64);

%% load grid
% details of the grid for reference velocity field
x1ref               = ds.x1ref;
x2ref               = ds.x2ref;
x3ref               = ds.x3ref;
domain_lim          = ds.domain_lim;

% details of the grid for reconstructed velocity field
x1vec               = ds.x1vec;
x2vec               = ds.x2vec;
x3vec               = ds.x3vec;
n_grid              = [length(x1vec) length(x2vec) length(x3vec)];
[x1m,x2m,x3m]       = ndgrid(x1vec,x2vec,x3vec);

%% load velocity field
% velocity field sampled on particle tracks
xp                  = ds.xp{1};
up                  = ds.up{1};
n_p_recon           = size(xp,2);
% flow reconstruction on grid
ui_recon            = ds.ui_recon;
%warning('using ensemble realisation')
%ui_recon=permute(ds.ui_ensemble(:,:,:,:,1),[2 3 4 1]);
if isfield(ds,'ui_uncertainty')
    ui_uncertainty  = ds.ui_uncertainty;
else
    ui_uncertainty=nan(size(ui_recon));
end
% interpolate reference
ui_ref              = zeros([n_grid 3]);
for component = 1 : 3
    ui_ref(:,:,:,component) = interpn(x1ref, x2ref, x3ref, ds.ui_ref(:,:,:,component), x1m, x2m, x3m, 'spline');
end

%% load metadata about the flow
flow                = ds.flow;
flow.u_prime        = sqrt(2/3*flow.moments.tke(end));
flow.tau_eta        = flow.moments.enstrophy(end).^-0.5;
flow.eta            = sqrt(flow.parameters.nu*flow.tau_eta);

%% calculate statistics of error
% pressure error
p_error             = ds.p_recon - ds.p_ref;
p_error_ms          = mean(p_error.^2,'all');
p_ref_ms            = mean(ds.p_ref.^2,'all');
% velocity error
ui_error            = ui_recon-ui_ref;
ui_mse_profile      = squeeze(mean(ui_error.^2,[2 3]));
ui_uncertainty_profile=squeeze(mean(ui_uncertainty,[2 3]));
% volume averages of error and uncertainty
ui_mse_vav          = squeeze(mean(ui_error.^2, [1 2 3]));
ui_uncert_vav       = squeeze(mean(ui_uncertainty,[1 2 3]));
% total kinetic energy
ui_tke_vav          = 0.5 * squeeze(mean(ui_recon.^2, [1 2 3]));
% velocity gradient error
vgt_ref             = zeros([n_grid 3 3]);
vgt_recon           = zeros([n_grid 3 3]);
for c = 1 : 3
    [vgt_ref(:,:,:,c,2)  , vgt_ref(:,:,:,c,1)  , vgt_ref(:,:,:,c,3)] = ...
        gradient(ui_ref(:,:,:,c)  , x2ref, x1ref, x3ref);
    [vgt_recon(:,:,:,c,2), vgt_recon(:,:,:,c,1), vgt_recon(:,:,:,c,3)] = ...
        gradient(ui_recon(:,:,:,c), x2ref, x1ref, x3ref);
end
vgt_error           = vgt_recon - vgt_ref;
vgt_error_rms       = squeeze(rms(vgt_error,[1 2 3]));
A_ref               = permute(vgt_ref, [4 5 1 2 3]);
A_recon             = permute(vgt_recon,[4 5 1 2 3]);
Q_ref               = -1/2 * ndtrace(pagemtimes(A_ref,A_ref));
Q_recon             = -1/2 * ndtrace(pagemtimes(A_recon,A_recon));
Q_error             = Q_recon - Q_ref;
Q_error_rms         = rms(Q_error(:));
Q_ref_rms           = rms(Q_ref(:));
Q_error_mean        = mean(Q_error,'all');

% acceleration
ap_error            = ds.ap{1} - ds.ap_recon;
ap_error_rms        = rms(ap_error,2);
ap_correlation      = zeros(3,1);
for c = 1 : 3
    R               = corrcoef(ds.ap{1}(c,:), ds.ap_recon(c,:));
    ap_correlation(c)= R(1,2);
end

%% report statistics of error
fprintf('Error statistics:\n');
fprintf('Total Kinetic Energy:    x %6.4f y %6.4f z %6.4f (%6.4f total) m^2/s^2\n', ui_tke_vav, sum(ui_tke_vav));
fprintf('Mean Square Error:       x %6.4f y %6.4f z %6.4f (%6.4f total) m^2/s^2\n', ui_mse_vav, sum(ui_mse_vav));
fprintf('Mean Square Uncertainty: x %6.4f y %6.4f z %6.4f (%6.4f total) m^2/s^2\n', ui_uncert_vav, sum(ui_uncert_vav));
fprintf('Acceleration error:      x %6.4f y %6.4f z %6.4f (%6.4f total) m^2/s^4\n', ap_error_rms.^2, sum(ap_error_rms.^2));
fprintf('Model accn. noise:       %6.4f m^2/s^4\n', ds.gpmodel.accNoiseVariance);
fprintf('Acceleration R^2     :   x %6.4f y %6.4f z %6.4f\n', ap_correlation);
fprintf('Velocity gradient error: dudx %6.4f dudy %6.4f dudz %6.4f tau_eta\n', vgt_error_rms(1,:)*flow.tau_eta)
fprintf('                         dvdx %6.4f dvdy %6.4f dvdz %6.4f tau_eta\n', vgt_error_rms(2,:)*flow.tau_eta)
fprintf('                         dwdx %6.4f dwdy %6.4f dwdz %6.4f tau_eta\n', vgt_error_rms(3,:)*flow.tau_eta)
fprintf('                         %6.4f/tau_eta total\n', sqrt(mean(vgt_error_rms.^2,'all'))*flow.tau_eta);
fprintf('Q field error:           %6.4f/tau_eta^2\n', Q_error_rms*flow.tau_eta^2);
fprintf('Q mean error:            %6.4f/tau_eta^2\n', Q_error_mean*flow.tau_eta^2);
fprintf('Q rms                    %6.4f/tau_eta^2\n', Q_ref_rms*flow.tau_eta^2);
fprintf('p rms error              %6.4f u''^2\n', sqrt(p_error_ms) / (0.5*flow.u_prime^2));
fprintf('p rms fluctuation        %6.4f u''^2\n', sqrt(p_ref_ms) / (0.5*flow.u_prime^2));


%% display slice in 2D
idx     = 1;
ui_recon= ds.ui_recon;%ds.ui_ensemble(:,:,:,:,idx);

figure(fig_offset+2);
%clf;
c       = 2;
ix3     = 64;%find(x3vec==0);
scale   = 4;
eta_ref = ds.flow.eta;
bg      = sqrt(sum(ui_error(:,:,ix3,:).^2,4))/ds.flow.u_prime;
%bg      = sqrt(sum(ui_uncertainty(:,:,ix3,:),4))/ds.flow.u_prime;
xp_sel  = ds.xp{1};
up_sel  = ds.up{1};
ap_sel  = ds.ap{1};

% background
h = pcolor(x2vec/eta_ref, x1vec/eta_ref, bg);
set(h,'edgecolor', 'none', 'FaceColor', 'interp');
hold on;
% reconstructed vectors
rx=1:4:length(x1vec);
ry=1:4:length(x2vec);
% reference vectors
quiversc(x2m(rx,ry,ix3)/eta_ref, x1m(rx,ry,ix3)/eta_ref, ui_ref(rx,ry,ix3,2), ui_ref(rx,ry,ix3,1), scale, 'color', [1 0 0]);
% reconstructed
cmap=0*brewermap(5,'Greys');
quiversc(x2m(rx,ry,ix3)/eta_ref, x1m(rx,ry,ix3)/eta_ref, ui_recon(rx,ry,ix3,2), ui_recon(rx,ry,ix3,1), scale, 'color', cmap(idx,:));
% data points
dx3=mean(diff(x3vec));
r=abs(xp_sel(3,:) - x3vec(ix3)) < dx3;
plot(xp_sel(2,r)/eta_ref, xp_sel(1,r)/eta_ref, 'ko', 'markerfacecolor', 'k', 'markersize', 4);
%quiversc(xp_sel(2,:), xp_sel(1,:), up_sel(2,:), up_sel(1,:), scale, 'r');

axis equal tight xy;
cb=colorbar;
%cmap=flip(brewermap(64,'RdBu'));
%caxis([-1 1]*0.3);
cmap=brewermap(64,'PuBu');
caxis([0 .2]);
colormap(cmap);
xlim(x2vec([1 end])/eta_ref);
ylim(x1vec([1 end])/eta_ref);
title(cb,'$|\Delta u|/u''$', 'interpreter', 'latex', 'fontsize', font_size);
%title(cb,'$\sigma_u/u''$', 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
set(gca,'xtick',0:20:220,'ytick',0:20:220);
ylabel('$x_2/\eta$', 'interpreter', 'latex', 'fontsize', font_size);
xlabel('$x_1/\eta$', 'interpreter', 'latex', 'fontsize', font_size);
[~,titstr]=fileparts(src_file);
title(titstr, 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);

%% pressure field
figure(fig_offset+3);
clf;
bg_ary       = {ds.p_recon, ds.p_ref - ds.p_recon};
cbtitle      = {'$p$', '$\Delta p$'};
for tile = 1 : 2
    nexttile;
    bg           = bg_ary{tile}(:,:,ix3);
    scale        = 1;
    
    % background
    h = pcolor(x2vec/eta_ref, x1vec/eta_ref, bg);
    set(h,'edgecolor', 'none', 'FaceColor', 'interp');
    hold on;
    % data points
    dx3=mean(diff(x3vec));
    r=abs(xp_sel(3,:) - x3vec(ix3)) < dx3;
    plot(xp_sel(2,r)/eta_ref, xp_sel(1,r)/eta_ref, 'ko',...
        'markerfacecolor', 'k', 'markersize', 4);
    % reference acceleration
    quiversc(xp_sel(2,r)/eta_ref, xp_sel(1,r)/eta_ref, ...
        ds.ap_ref{2}(2,r), ds.ap_ref{2}(1,r), scale, 'b');
    % reconstructed
    quiversc(xp_sel(2,r)/eta_ref, xp_sel(1,r)/eta_ref, ...
        ds.ap_recon(2,r), ds.ap_recon(1,r), scale, 'k');
    % measured acceleration
    % quiversc(xp_sel(2,r)/eta_ref, xp_sel(1,r)/eta_ref, ...
    %     ds.ap{1}(2,r), ds.ap{1}(1,r), scale, 'r');
    
    cmap=brewermap(64,'RdBu');
    clim([-1 1]);
    colormap(cmap);
    axis equal;
    xlim(x2vec([1 end])/eta_ref);
    ylim(x1vec([1 end])/eta_ref);
    cb=colorbar;
    
    title(cb,cbtitle{tile}, 'interpreter', 'latex', 'fontsize', font_size);
    set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
    set(gca,'xtick',0:20:220,'ytick',0:20:220);
    ylabel('$x_2/\eta$', 'interpreter', 'latex', 'fontsize', font_size);
    xlabel('$x_1/\eta$', 'interpreter', 'latex', 'fontsize', font_size);
    [~,titstr]=fileparts(src_file);
    title(titstr, 'interpreter', 'latex', 'fontsize', font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
end

%% z-score histogram
n_z_bins= 100;
n_z_edges=n_z_bins+1;
z_score = ui_error ./ sqrt(ui_uncertainty);
z_edges = linspace(-4,4,n_z_edges);
z_score_cdf = zeros(1,n_z_edges,1);
for b=1:n_z_edges
    z_score_cdf(b) = nnz(z_score < z_edges(b)) / numel(z_score);
end

figure(fig_offset+5);
clf;
plot(z_edges, z_score_cdf, 'k.-');
hold on;
plot(z_edges, normcdf(z_edges), 'k-', 'linewidth', 2, 'DisplayName', '$\mathcal{N}(0,1)$');
pbaspect([4/3 1 1]);


return;

%% display reconstruction in 3D
figure(fig_offset+1);
clf;
% select which field to plot
ui_plot     = Q_recon*flow.tau_eta^2; 

% options for velocity field visualisation
scale       = 2; % scale factor for vectors
rng         = 1:n_p_recon; % subset of particles to plot
showvec     = false; % show vector field
showpart    = false; % show particle cloud 
showpartvec = true;% show particle vectors
showslice   = true; % show slice through velocity field
component   = 1;    % velocity component to show on slices
r1slice     = [1 64];floor(n_grid(1)/2);
r2slice     = [1 64];floor(n_grid(2)/2);
r3slice     = [1 64];floor(n_grid(3)/2);

xp_hat      = xp/flow.eta;
x1m_hat     = x1m/flow.eta;
x2m_hat     = x2m/flow.eta;
x3m_hat     = x3m/flow.eta;

c_lim       = [-1 1];
cmap        = parula(64);

hold on;

% show particles with velocity vectors
if showpart
    mcolor=[0 0 0]*.8;
    h_scat = plot3(xp_hat(1,rng), xp_hat(2,rng), xp_hat(3,rng), 'o', 'color', mcolor, 'markerfacecolor', mcolor, 'markersize', 2);
    h_quiv = quiver3(xp_hat(1,rng), xp_hat(2,rng), xp_hat(3,rng), ...
        scale*up(1,rng), scale*up(2,rng), scale*up(3,rng), 0, 'k-');
    set(h_quiv, 'linewidth', 1);
end

% show velocity vectors on coarsened grid
if showvec
    r1=1:4:n_grid(1);
    r2=1:4:n_grid(2);
    r3=1:4:n_grid(3);
    quiver3sc(x1m_hat(r1,r2,r3),x2m_hat(r1,r2,r3),x3m_hat(r1,r2,r3), ...
        ui_plot(r1,r2,r3,1), ui_plot(r1,r2,r3,2), ui_plot(r1,r2,r3,3), scale, 'k');
end

% show slices through (a single component) of the velocity field
if showslice
    % draw a slice through velocity field
    hslice = slicen(...
        x1m_hat, x2m_hat, x3m_hat, ...
        ui_plot(:,:,:,component), ...
        x1vec(r1slice)/flow.eta, ...
        x2vec(r2slice)/flow.eta,...
        x3vec(r3slice)/flow.eta);
    set(hslice, 'edgecolor', 'none', 'facecolor', 'interp');
    % set up colorbar
    clim([-1 1]);
    colormap(cmap);
    cb=colorbar;
    title(cb, sprintf('$u_%d$', component), 'interpreter', 'latex', 'fontsize', font_size);
    set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
end

axis equal xy;
view(135,30);
box on;
xlabel('$y/\eta$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$x/\eta$', 'interpreter', 'latex', 'fontsize', font_size);
zlabel('$z/\eta$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
set(gcf,'color','w');
colormap(brewermap(64,'RdBu'))
camlight headlight;
lighting gouraud;
axis tight;

%% plot error profile
figure(fig_offset+3);
clf;
cmap= colororder;
for c = 1 : 3
    legstr = sprintf('$\\langle \\Delta u_%d^2\\rangle^{1/2}$', c);
    plot(x1vec/flow.eta, ui_mse_profile(:,c).^0.5, '-', 'color', cmap(c,:), 'DisplayName', legstr);
    hold on;
    legstr = sprintf('$\\sigma_%d$', c);
    plot(x1vec/flow.eta, ui_uncertainty_profile(:,c).^0.5, '--', 'color', cmap(c,:), 'DisplayName', legstr);
end
set(legend, ...
    'Location','North',...
    'interpreter','latex', ...
    'fontsize',font_size, ...
    'Orientation','Horizontal', ...
    'NumColumns',2);
set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
xlabel('$x_1/\eta$','interpreter','latex','fontsize',font_size);
ylabel('RMS error $\langle\Delta u^2\rangle^{1/2}$','interpreter','latex','fontsize',font_size);
xlim(x1vec([1 end])/flow.eta);
pbaspect([4/3 1 1]);
ylim([0 1].*ylim);

%% extrapolate
fprintf('extrapolating velocity field...\n')
[x1e,x2e,x3e] = ndgrid(gpmodel.x1vec, gpmodel.x2vec, gpmodel.x3vec);
x_extrap = [x1e(:) x2e(:) x3e(:)]';
u_extrap = gpmodel.designMatrixProduct(ds.weights, x_extrap);
u_extrap = reshape(u_extrap', [gpmodel.n_x 3]);

%% display slice in 2D
figure(fig_offset+4);
clf;
c       = 2;
ix3     = 32;%find(x3vec==0);
scale   = 5;
eta_ref = ds.flow.eta;
bg      = u_extrap(:,:,ix3,3) / ds.flow.u_prime;
xp_sel  = ds.xp{1};
up_sel  = ds.up{1};
ap_sel  = ds.ap{1};

% background
h = pcolor(gpmodel.x2vec/eta_ref, gpmodel.x1vec/eta_ref, bg);
set(h,'edgecolor', 'none', 'FaceColor', 'interp');
hold on;
% reconstructed vectors
rx=1:4:length(gpmodel.x1vec);
ry=1:4:length(gpmodel.x2vec);
quiversc(x2e(rx,ry,ix3)/eta_ref, x1e(rx,ry,ix3)/eta_ref, ...
    u_extrap(rx,ry,ix3,2), u_extrap(rx,ry,ix3,1), scale, 'color', 'k');
% data points
dx3=mean(diff(x3vec));
r=abs(xp_sel(3,:) - x3vec(ix3)) < dx3;
plot(xp_sel(2,r)/eta_ref, xp_sel(1,r)/eta_ref, 'ko', 'markerfacecolor', 'k', 'markersize', 3);
% domain
plot(ds.domain_lim([1 2 2 1 1],2)/eta_ref, ds.domain_lim([1 1 2 2 1],1)/eta_ref, 'k-', 'LineWidth', 2);

axis equal tight xy;
cb=colorbar;
cmap=flip(brewermap(64,'RdBu'));
clim([-1 1]*2);
colormap(cmap);
xlim(gpmodel.x2vec([1 end])/eta_ref);
ylim(gpmodel.x1vec([1 end])/eta_ref);
title(cb,'$u_3/u''$', 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
set(gca,'xtick',0:40:440,'ytick',0:40:440);
ylabel('$x_2/\eta$', 'interpreter', 'latex', 'fontsize', font_size);
xlabel('$x_1/\eta$', 'interpreter', 'latex', 'fontsize', font_size);
[~,titstr]=fileparts(src_file);
title(titstr, 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);

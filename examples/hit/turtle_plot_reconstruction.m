addpath([pwd '/../../../misc/']);
addpath(genpath([fileparts(mfilename('fullpath')) '/core']));

%% input parameters
src_dir             = 'L:\turtle\p512_decay';
simname             = 'p512';
%recon_pat           = '%s/downsample%dx/t%06d/reference/s%04d-ufc.mat';
%recon_pat           = '%s/downsample%dx/t%06d/noise3/s%04d/B00001.mat';
%recon_pat           = '%s/downsample%dx/t%06d/noise0/s%04d-r3.mat';
recon_pat           = '%s/downsample%dx/t%06d/noise1/s%04d-homo128.mat';

downsample          = 2;
tstep               = 16416;% 8160;
sampleid            = 1;

font_size           = 28;
fig_offset          = 0;
b_plot_uncertainty  = 0;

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

flow.u_prime        = sqrt(2/3*flow.moments.tke(end));
flow.tau_eta        = flow.moments.enstrophy(end).^-0.5;
flow.eta            = sqrt(flow.parameters.nu*flow.tau_eta);

if ~isfield(fs, 'x1vec')
    x1vec=linspace(-1,0,length(x1ref));
    x2vec=x2ref;
    x3vec=x3ref;
else
    x1vec           = fs.x1vec;
    x2vec           = fs.x2vec;
    x3vec           = fs.x3vec;
end

if ~isfield(fs,'ui_uncertainty')
    fs.ui_uncertainty=nan(size(fs.ui_recon));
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
ui_uncert_vav       = squeeze(mean(fs.ui_uncertainty,[1 2 3]));           
ui_error_profile    = squeeze(sqrt(var(ui_error,[],[2 3])));
ui_error_vav        = squeeze(mean(ui_error.^2, [1 2 3]));

fprintf('Velocity MSE:  %10g %10g %10g [m^2/s^2]\n', ui_error_vav);
fprintf('               %10g %10g %10g u''^2\n', ui_error_vav/flow.u_prime^2);
fprintf('Total MSE:     %g\n', sum(ui_error_vav));

%% evaluate velocity gradients
V               = struct('winCtrsX', x1vec, 'winCtrsY', x2vec, 'winCtrsZ', x3vec, ...
    'ux', ui_recon(:,:,:,1), 'uy', ui_recon(:,:,:,2), 'uz', ui_recon(:,:,:,3));
Vref            = struct('winCtrsX', x1vec, 'winCtrsY', x2vec, 'winCtrsZ', x3vec, ...
    'ux', ui_ref(:,:,:,1), 'uy', ui_ref(:,:,:,2), 'uz', ui_ref(:,:,:,3));

V               = gradient_fun(V, @gradient_o2, {'QA', 'QW'});
Vref            = gradient_fun(Vref, @gradient_o2, {'QA', 'QW'});

w_error         = Vref.omega-V.omega;
w_error_mse     = mean(w_error.^2, 2:4);
Q_error         = Vref.QA-V.QA;
Q_error_rmse    = sqrt(mean(Q_error.^2,'all'));
fprintf('Vorticity MSE:%10g %10g %10g [s^-1]\n', w_error_mse);
fprintf('              %10g %10g %10g tau_eta^-2\n', w_error_mse*flow.tau_eta^2);
fprintf('Q RMSE:       %10g [s^-2]\n', Q_error_rmse);
fprintf('              %10g tau_eta^-2\n', Q_error_rmse*flow.tau_eta^2);

%% display reconstruction in 3D
figure(fig_offset+1);
clf;
scale       = 2;
rng         = 1:n_p_recon;%min(1000,n_p_recon);
c           = 1;
showvec     = false; % show vector field
showpart    = true; % show particle cloud 
showpartvec = false;% show particle vectors
showsurf    = true; % show isosurfaces
r1slice     = 1;
r2slice     = 1;n_grid(2);
r3slice     = 1;%n_grid(3);

xp_hat      = xp/flow.eta;
x1m_hat     = x1m/flow.eta;
x2m_hat     = x2m/flow.eta;
x3m_hat     = x3m/flow.eta;

Vplot       = V;
u_hat       = Vplot.ux / flow.u_prime;
omega_hat   = squeeze(Vplot.omega(c,:,:,:)) * flow.tau_eta;
enst_hat    = Vplot.QW*4 * flow.tau_eta^2;

c_lim       = [-1 1];
cmap        = redblue;
colormap(gca, cmap);
clim(c_lim);
hold on;
    

if showpart
    mcolor=[0 0 0]*.8;
    h_scat = plot3(xp_hat(1,rng), xp_hat(2,rng), xp_hat(3,rng), 'o', 'color', mcolor, 'markerfacecolor', mcolor, 'markersize', 2);
end

if showpartvec
    h_quiv = quiver3(xp_hat(1,rng), xp_hat(2,rng), xp_hat(3,rng), ...
        scale*up(1,rng), scale*up(2,rng), scale*up(3,rng), 0, 'k-');
    set(h_quiv, 'linewidth', 1);
end

% slices
%h_slice = slicen(x1vec, x2vec, x3vec, enst_hat, x1vec(1), x2vec(end), x3vec(end));
%set(h_slice, 'EdgeColor', 'none', 'FaceColor', 'interp');

if showvec
    % velocity on slices
    % y-z plane
    r1=r1slice;
    r2=1:n_grid(2);
    r3=1:n_grid(3);
    quiver3sc(x1m_hat(r1,r2,r3),x2m_hat(r1,r2,r3),x3m_hat(r1,r2,r3), ...
        0*Vplot.ux(r1,r2,r3), Vplot.uy(r1,r2,r3), Vplot.uz(r1,r2,r3), scale, 'k');
    % x-z plane
    r1=1:n_grid(1);
    r2=r2slice;
    r3=1:n_grid(3);
    quiver3sc(x1m_hat(r1,r2,r3),x2m_hat(r1,r2,r3),x3m_hat(r1,r2,r3), ...
        Vplot.ux(r1,r2,r3), 0*Vplot.uy(r1,r2,r3), Vplot.uz(r1,r2,r3), scale, 'k');
    % x-y plane
    r1=1:1:n_grid(1);
    r2=1:1:n_grid(2);
    r3=r3slice;
    quiver3sc(x1m_hat(r1,r2,r3),x2m_hat(r1,r2,r3),x3m_hat(r1,r2,r3), ...
        Vplot.ux(r1,r2,r3), Vplot.uy(r1,r2,r3), 0*Vplot.uz(r1,r2,r3), scale, 'k');
end

if showsurf
    enst_max  = max(enst_hat, [], 'all');  
    enst_levels= [1.5];%[.2 .5]* enst_max;
    h_surf  = [];
    for n = 1 : length(enst_levels)
        fv      = isosurfacend(x1m_hat, x2m_hat, x3m_hat, enst_hat, enst_levels(n));
        fv_caps = isocapsnd(x1m_hat, x2m_hat, x3m_hat, enst_hat, enst_levels(n));
        n_verts =size(fv.vertices,1);
        nc  = isocolorsnd(x1m_hat, x2m_hat, x3m_hat, u_hat, fv.vertices);
        h_surf(n) = patch(fv, 'FaceColor', 'interp', ...
            'EdgeColor', 'none', ...
            'FaceVertexCData', nc);
        patch(fv_caps, 'EdgeColor', 'none', 'FaceColor', [.2 .2 .2]);
    end
end

axis equal xy;
%view(45,-60);
view(135,30);
%camup([1 0 0]);
box on;
xlabel('$y/\eta$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$x/\eta$', 'interpreter', 'latex', 'fontsize', font_size);
zlabel('$z/\eta$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
caxis([-1 1]);

%cb=colorbar;
%title(cb,'$v^+$', 'interpreter', 'latex', 'fontsize', font_size);
%set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
set(gcf,'color','w');

camlight headlight;
%camlight(30,-60)
lighting gouraud;
axis tight;
return;
%% plot error profile
figure(fig_offset+3);
clf;
plot(x1vec, ui_error_profile, '-');
if b_plot_uncertainty
    hold on;
    plot(x1vec, squeeze(mean(fs.ui_uncertainty,[2 3])).^0.5, '--');
end
set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
xlabel('$y/h$','interpreter','latex','fontsize',font_size);
ylabel('RMS error $\langle\Delta u^2\rangle^{1/2}$','interpreter','latex','fontsize',font_size);

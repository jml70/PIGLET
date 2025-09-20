addpath([pwd '/../misc/']);
makepath;

%% input parameters
src_dir             = 'L:\turtle\p512';
simname             = 'p512';
recon_pat           = '%s/downsample%dx/t%06d/noise0/s%04d-t0.mat';
flowfit_pat         = '%s/downsample%dx/t%06d/noise0/s%04d-t0-flowfit.mat';
subdomain_range     = 1;

gamma               = 1000;% weighting parameter for physics loss
maxiter             = 100;% maximum number of L-BFGS-B iterations
pgtol               = 1e-6;% convergence tolerance for L-BFGS

downsample          = 2;
tstep               = 8160;

font_size           = 28;
fig_offset          = 10;

%% iterate over reconstruction
n_sample            = length(subdomain_range);

for s = 1 : n_sample
    %% load
    sampleid            = subdomain_range(s);
    src_file            = sprintf(recon_pat, src_dir, downsample, tstep, sampleid);
    fprintf('loading reconstruction from %s\n', src_file);
    fs                  = load(src_file);
    x1ref               = fs.x1ref;
    x2ref               = fs.x2ref;
    x3ref               = fs.x3ref;
    flow                = fs.flow;
    domain_lim          = fs.domain_lim;
    n_grid              = size(fs.ui_recon,1:3);
    n_BC                = prod(n_grid) - prod(n_grid-2);

    %% options for L-BGFS-B optimisation
    opts                = struct();
    opts.gamma          = gamma;    % physics loss strength
    opts.maxIts         = maxiter;  % maximum number of iterations
    opts.pgtol          = pgtol;    % convergence tolernace

    %% evaluate flowfit
    xp                  = fs.xp_ref{1};
    inside              = xp(1,:) > fs.x1vec(1) & xp(1,:) < fs.x1vec(end) ...
                        & xp(2,:) > fs.x2vec(1) & xp(2,:) < fs.x2vec(end) ...
                        & xp(3,:) > fs.x3vec(1) & xp(3,:) < fs.x3vec(end);
    xp                  = xp(:,inside);
    up                  = fs.up_ref{1}(:,inside);
    ap                  = fs.ap_ref{1}(:,inside);
    
    [fs.ui_flowfit, fs.p_flowfit, fs.up_flowfit, fs.ap_flowfit] = INSEfit(...
        fs.x1vec, fs.x2vec, fs.x3vec, ...
        fs.ui_recon, max(1e-4,fs.ui_uncertainty), ...
        xp, up, ap, ...
        flow.parameters.nu, opts);

    %% evaluate acceleration error without FlowFit
    interior= true(n_grid);
    interior([1 end],:,:) = false;
    interior(:,[1 end],:) = false;
    interior(:,:,[1 end]) = false;
    boundary= ~interior;

    p_BC=fs.p_flowfit(boundary);
    u_prime=fs.ui_flowfit-fs.ui_recon;
    %disp(p_BC(1:10)')
    [res1,~,~,~,fs.ap_kriging]= INSEresidual(...
        fs.x1vec, fs.x2vec, fs.x3vec, ...
        fs.ui_recon, max(1e-4,fs.ui_uncertainty), ...
        u_prime, p_BC, ... 
        xp, up, ap, ...
        flow.parameters.nu, opts.gamma);
    fprintf('initial residual: %g\n', res1);
        %zeros(size(fs.ui_recon)), zeros(n_BC,1), ...
end

%% interpolate reference on reconstruction grid
assert(isequal(fs.x1vec,fs.x1ref))
ui_recon=fs.ui_flowfit;
x1vec=fs.x1vec;
x2vec=fs.x2vec;
x3vec=fs.x3vec;
[x1m,x2m,x3m]   = ndgrid(x1vec, x2vec, x3vec);

%% evaluate velocity gradients
Vref            = struct('winCtrsX', x1vec, 'winCtrsY', x2vec, 'winCtrsZ', x3vec, ...
    'ux', fs.ui_ref(:,:,:,1), 'uy', fs.ui_ref(:,:,:,2), 'uz', fs.ui_ref(:,:,:,3));
Vkriging        = struct('winCtrsX', x1vec, 'winCtrsY', x2vec, 'winCtrsZ', x3vec, ...
    'ux', fs.ui_recon(:,:,:,1), 'uy', ui_recon(:,:,:,2), 'uz', ui_recon(:,:,:,3));
Vflowfit        = struct('winCtrsX', x1vec, 'winCtrsY', x2vec, 'winCtrsZ', x3vec, ...
    'ux', fs.ui_flowfit(:,:,:,1), 'uy', fs.ui_flowfit(:,:,:,2), 'uz', fs.ui_flowfit(:,:,:,3));

Vkriging        = gradient_fun(Vkriging, @gradient_o2, {'QA', 'QW'});
Vflowfit        = gradient_fun(Vflowfit, @gradient_o2, {'QA', 'QW'});
Vref            = gradient_fun(Vref    , @gradient_o2, {'QA', 'QW'});

%% evaluate residual
ui_error_kriging= fs.ui_recon-fs.ui_ref;
ui_error_flowfit= fs.ui_flowfit-fs.ui_ref;
ui_delta_flowfit= fs.ui_flowfit - fs.ui_recon;
mse_profile_kriging=squeeze(mean(ui_error_kriging.^2,[2 3]));
mse_profile_flowfit=squeeze(mean(ui_error_flowfit.^2,[2 3]));
ui_mse_kriging  = (squeeze(mean(ui_error_kriging.^2, [1 2 3])));
ui_mse_flowfit  = (squeeze(mean(ui_error_flowfit.^2, [1 2 3])));
ui_mse_delta    = squeeze(mean(ui_delta_flowfit.^2,[1 2 3]));

ap_error_flowfit= fs.ap_flowfit - ap;
ap_error_kriging= fs.ap_kriging - ap;
ap_mse_flowfit  = mean(ap_error_flowfit.^2,2);
ap_mse_kriging  = mean(ap_error_kriging.^2,2);

vgt_mse_kriging =mean((Vref.Aij-Vkriging.Aij).^2,'all');
vgt_mse_flowfit =mean((Vref.Aij-Vflowfit.Aij).^2,'all');

fprintf('Velocity mean square error: \n')
fprintf('   Kriging: %e %e %e\n', ui_mse_kriging);
fprintf('   Flowfit: %e %e %e\n', ui_mse_flowfit);
fprintf('   Delta:   %e %e %e\n', ui_mse_delta);
fprintf('Acceleration mean square error:\n');
fprintf('   Typical: %e %e %e\n', mean(ap.^2,2));
fprintf('   Kriging: %e %e %e\n', ap_mse_kriging);
fprintf('   Flowfit: %e %e %e\n', ap_mse_flowfit);
fprintf('VGT error:\n');
fprintf('   Typical: %g\n', mean(Vref.Aij.^2,'all'));
fprintf('   Kriging: %g\n', vgt_mse_kriging);
fprintf('   Flowfit: %g\n', vgt_mse_flowfit);

%% statistics of pressure

fprintf('Pressure RMS:\n')
fprintf('   Overall:  %g\n', rms(fs.p_flowfit(:)));
fprintf('   Boundary: %g\n', rms(fs.p_flowfit(boundary)));
fprintf('   Interior: %g\n', rms(fs.p_flowfit(interior)));

%% display pressure field reconstruction in 3D
figure(1);
clf;
scale=0.01;
plot3(xp(1,:), xp(2,:), xp(3,:), 'ko', 'markerfacecolor', 'k', 'markersize', 4);
hold on;
%quiver3sc(xp_sel(1,:), xp_sel(2,:), xp_sel(3,:), ...
%    up_sel(1,:), up_sel(2,:), up_sel(3,:), scale, 'k-');

quiver3sc(xp(1,:), xp(2,:), xp(3,:), ...
   ap(1,:), ap(2,:), ap(3,:), scale, 'k-');
quiver3sc(xp(1,:), xp(2,:), xp(3,:), ...
   fs.ap_flowfit(1,:), fs.ap_flowfit(2,:), fs.ap_flowfit(3,:), scale, 'r-');


c = 1;
%h_slice = slicen(x1vec, x2vec, x3vec, ui_recon(:,:,:,c), x1vec([1 end]), x2vec(end), x3vec(end));
%h_slice = slicen(x1vec, x2vec, x3vec, fs.p_flowfit, x1vec([1 end]), x2vec(end), x3vec(end));
h_slice = slicen(x1vec, x2vec, x3vec, fs.p_flowfit, x1vec(32), x2vec(32), x3vec(32));

set(h_slice, 'EdgeColor', 'k', 'FaceColor', 'interp');

axis equal xy;
xlim(x1vec([1 end]));
ylim(x2vec([1 end]));
zlim(x3vec([1 end]));
view(30,-60);
camup([1 0 0]);
box on;
xlabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$x/h$', 'interpreter', 'latex', 'fontsize', font_size);
zlabel('$z/h$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
cb=colorbar;
%caxis([-1 1]*3);
colormap(redblue);
title(cb,'$v/U_b$', 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);

%% display pressure field reconstruction in 2D
figure(2);
clf;
c = 2;
ix3=32;%find(x3vec==0);
scale=.05;
%bg = ui_error(:,:,ix3,c);
bg = fs.p_flowfit(:,:,ix3);

% background
h = pcolor(x2vec, x1vec, bg);
set(h,'edgecolor', 'none', 'FaceColor', 'interp');
hold on;
% reconstructed vectors
rx=1:2:length(x1vec);
ry=1:2:length(x2vec);
%quiversc(x2m(rx,ry,ix3), x1m(rx,ry,ix3), ui_recon(rx,ry,ix3,2), ui_recon(rx,ry,ix3,1), scale, 'r-');
% reference vectors
%quiversc(x2m(rx,ry,ix3), x1m(rx,ry,ix3), ui_ref(rx,ry,ix3,2), ui_ref(rx,ry,ix3,1), scale, 'k-');
% data points
%plot(xp_sel(2,:), xp_sel(1,:), 'ro', 'markerfacecolor', 'r', 'markersize', 4);
%quiversc(xp_sel(2,:), xp_sel(1,:), up_sel(2,:), up_sel(1,:), scale, 'r');

ascale=0.005;
dx3 = mean(diff(x3vec));
rng= abs(xp(3,:) - x3vec(ix3)) < dx3;
plot(xp(2,rng), xp(1,rng), 'ko','markerfacecolor','k','markersize',4);
quiversc(xp(2,rng), xp(1,rng), ap(2,rng), ap(1,rng), ascale, 'k');
quiversc(xp(2,rng), xp(1,rng), fs.ap_flowfit(2,rng), fs.ap_flowfit(1,rng),ascale, 'r');

axis equal tight xy;
cb=colorbar;
colormap(redblue);
%caxis([-1 1]*0.2);
xlim(x2vec([1 end]));
ylim(x1vec([1 end]));
title(cb,'$p$', 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);

ylabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
xlabel('$x/h$', 'interpreter', 'latex', 'fontsize', font_size);
title('Pressure Reconstruction', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);

%% display velocity field reconstruction in 2D
figure(3);
clf;
scale=.05;
%bg = ui_error_flowfit(:,:,ix3,c);
bg = ui_delta_flowfit(:,:,ix3,c) ./ sqrt(fs.ui_uncertainty(:,:,ix3,c));
%bg = 4*(Vflowfit.QW(:,:,ix3)-Vref.QW(:,:,ix3));

% background
h = pcolor(x2vec, x1vec, bg);
set(h,'edgecolor', 'none', 'FaceColor', 'interp');
hold on;
% reconstructed vectors
rx=1:2:length(x1vec);
ry=1:2:length(x2vec);
%quiversc(x2m(rx,ry,ix3), x1m(rx,ry,ix3), fs.ui_flowfit(rx,ry,ix3,2), fs.ui_flowfit(rx,ry,ix3,1), scale, 'r-');
% reference vectors
%quiversc(x2m(rx,ry,ix3), x1m(rx,ry,ix3), fs.ui_ref(rx,ry,ix3,2), fs.ui_ref(rx,ry,ix3,1), scale, 'k-');

% refernce data
plot(xp(2,rng), xp(1,rng), 'ko','markerfacecolor','k','markersize',2);

axis equal tight xy;
cb=colorbar;
colormap(redblue);
caxis([-1 1]*1);
xlim(x2vec([1 end]));
ylim(x1vec([1 end]));
%title(cb,'$\omega^2$', 'interpreter', 'latex', 'fontsize', font_size);
title(cb,'$\Delta u/\sigma$', 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);

ylabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
xlabel('$x/h$', 'interpreter', 'latex', 'fontsize', font_size);
title('Velocity Reconstruction', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);


%% plot error profile
figure(4);
clf;
plot(x1vec, mse_profile_kriging, 'o-');
hold on;
set(gca,'ColorOrderIndex',1);
plot(x1vec, mse_profile_flowfit, 'x--');

set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
xlabel('$y/h$','interpreter','latex','fontsize',font_size);
ylabel('MSE $\langle\Delta u^2\rangle$','interpreter','latex','fontsize',font_size);
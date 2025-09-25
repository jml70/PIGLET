%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% cross-validate data for Kriging reconstructions of CASE01 from the data assimilation challenge

src_dir     = 'L:\DAChallenge\DA_CASE01\DA_CASE01_TR\DA_CASE01_TR_ppp_0_010';
src_pat     = '%s/s%04d-cv10.mat';

tstep_range = 0;

n_bins      = 25;
h           = 0.1; % half height, m
U_bulk_ref  = 0.2; % bulk velocity, reference value, m/s
nu          = 1e-6; % kinematic viscosity of liquid
rho         = 1000; % density, kg/m^3
font_size   = 20;
fig_offset  = 0;

%% load prototype
src_file    = sprintf(src_pat, src_dir, tstep_range(1));
fprintf('load %s\n', src_file);
ds          = load(src_file);
flow        = ds.flow;
flow.tau_eta= sqrt(flow.nu/flow.epsilon);
% define grid for reconstruction
x1vec       = ds.x1vec;
x2vec       = ds.x2vec;
x3vec       = ds.x3vec;
[x1m,x2m,x3m]= ndgrid(ds.x1vec, ds.x2vec, ds.x3vec);
% size of grid elements for reconstruction
dx1         = mean(diff(ds.x1vec));
dx2         = mean(diff(ds.x2vec));
dx3         = mean(diff(ds.x3vec));
% size of bins for histogram of mean flow
x1_edges    = linspace(ds.domain_lim(1,1), ds.domain_lim(2,1), n_bins+1);
x2_edges    = linspace(ds.domain_lim(1,2), ds.domain_lim(2,2), n_bins+1);
x3_edges    = linspace(ds.domain_lim(1,3), ds.domain_lim(2,3), n_bins+1);
x2_ctrs     = 1/2*(x2_edges(1:end-1)+x2_edges(2:end));
x3_ctrs     = 1/2*(x3_edges(1:end-1)+x3_edges(2:end));
dx2_bin     = mean(diff(x2_edges));
dx3_bin     = mean(diff(x3_edges));
fprintf('grid spacing is %0.3f x %0.3f x %0.3f mm\n', [dx1 dx2 dx3]*1e3);
fprintf('bin spacing is  %0.3f x %0.3f mm\n', [dx2_bin, dx3_bin]*1e3);

%% initialise 
xi_hist     = zeros(n_bins,n_bins);
eiej_hist   = zeros(n_bins,n_bins,3,3);
eiej_mean   = zeros(3,3);
n_cv_total  = 0; % total number of points used for cross-validation

n_tstep     = length(tstep_range);

%% load data
for it = 1 : n_tstep
    %% load snapshot of tracers
    src_file    = sprintf(src_pat, src_dir, tstep_range(it));
    fprintf('load %s\n', src_file);
    ds          = load(src_file);

    pos         = ds.xp{1};
    vel         = ds.up{1};
    n_particles = size(pos,2);
    % clip position
    pos         = min(ds.domain_lim(2,:)', max(ds.domain_lim(1,:)', pos));

    %% interpolate cross-validation data using reserved data points
    pos_cv      = ds.xp_ref{1};
    vel_cv      = ds.up_ref{1};
    n_cv        = size(pos_cv,2);
    if n_cv == 0
        warning('there are no data for cross-validation');
        continue;
    end
    fprintf('   cross-validating with %d points\n', n_cv);
    
    up_interp   = zeros(size(pos_cv));
    for c=1:3
        up_interp(c,:) = interpn(ds.x1vec, ds.x2vec, ds.x3vec, ...
            ds.ui_recon(:,:,:,c), ...
            pos_cv(1,:), pos_cv(2,:), pos_cv(3,:), 'spline');
    end
    ui_error    = up_interp - vel_cv;

    %% add statistics
    eiej_mean   = eiej_mean + ui_error * ui_error';
    n_cv_total  = n_cv_total+ n_cv;     
    
    % binning average of error field
    [x2_idx,~]  = discretize(pos_cv(2,:), x2_edges);
    [x3_idx,~]  = discretize(pos_cv(3,:), x3_edges);
    valid       = ~isnan(x2_idx) & ~isnan(x3_idx);
    subs        = [x2_idx(1,valid)', x3_idx(1,valid)'];
    
    xi_hist     = xi_hist + accumarray(subs, 1);
    for i = 1 : 3
        for j = 1 : 3
            eiej              = ui_error(i,valid) .* ui_error(j,valid);
            eiej_hist(:,:,i,j)= eiej_hist(:,:,i,j) + accumarray(subs, eiej(:), [n_bins n_bins]);
        end
    end
end
% finish calculating statistics
eiej_mean   = eiej_mean / n_cv_total;
eiej_x2x3   = eiej_hist./xi_hist;
mse_x2x3    = 1/3*(eiej_x2x3(:,:,1,1) + eiej_x2x3(:,:,2,2) + eiej_x2x3(:,:,3,3));
rmse_x2x3   = sqrt(mse_x2x3);

% average over centre
x2ctr       = x2_ctrs > 0.1*flow.h;
x3ctr       = x3_ctrs > 0.1*flow.h;
mse_ctr     = nanmean(mse_x2x3(x2ctr,x3ctr),'all');
rmse_ctr    = sqrt(mse_ctr);
ui_error_rms= diag(eiej_mean).^0.5;

%% report
fprintf('cross-validation with %d points\n', n_cv_total);
fprintf('RMS error: %6.3f %6.3f %6.3f m/s\n', ui_error_rms);
fprintf('         : %6.3f %6.3f %6.3f U_bulk\n', ui_error_rms/flow.U_bulk);
fprintf('         : %6.3f %6.3f %6.3f u_tau\n', ui_error_rms/flow.u_tau);
fprintf('RMS error at centre:\n');
fprintf('           %6.3f mm/s\n', 1e3*rmse_ctr);
fprintf('           %6.3f U_bulk\n', rmse_ctr/flow.U_bulk);
fprintf('           %6.3f u_tau\n', rmse_ctr/flow.u_tau);

%% evaluate velocity gradients
V               = struct('winCtrsX', ds.x1vec, 'winCtrsY', ds.x2vec, 'winCtrsZ', ds.x3vec, ...
    'ux', ds.ui_recon(:,:,:,1), 'uy', ds.ui_recon(:,:,:,2), 'uz', ds.ui_recon(:,:,:,3));
V               = gradient_fun(V, @gradient_o2, {'QA', 'QW', 'QS'});

enst_mean       = mean(V.QW*4,'all');
diss_mean       = mean(-V.QS*2,'all')*flow.nu;
divU            = ndtrace(V.Aij);
divU_rms        = sqrt(mean(divU.^2,'all'));
fprintf('mean square::\n');
fprintf('   dissipation %g W/kg\n', diss_mean);
fprintf('               %g epsilon\n', diss_mean / flow.epsilon);
fprintf('   enstrophy   %g [s^-2]\n', enst_mean);
fprintf('               %g tau_eta^-2\n', enst_mean*flow.tau_eta^2);
fprintf('   divergence  %g [s^-1]\n', divU_rms);
fprintf('               %g tau_eta^-1\n', divU_rms*flow.tau_eta);

%% plot number density 
figure(fig_offset+2);
clf;

nexttile;

imagesc(x2_ctrs, x3_ctrs, xi_hist')
axis equal tight xy;
xlabel('$y$','Interpreter','latex','FontSize',font_size);
ylabel('$z$','Interpreter','latex','FontSize',font_size);
cb=colorbar;
title('Number Density of Particles');
set(gca,'FontSize',font_size,'TickLabelInterpreter','latex');

%% plot error per velocity component
figure(fig_offset+3);
layout = tiledlayout(1,3,'TileSpacing','compact','Padding','compact');
 
for i = 1 : 3
    %% particle mean
    nexttile(i);
    imagesc(x2_ctrs, x3_ctrs, sqrt(eiej_x2x3(:,:,i,i))'/flow.U_bulk)

    axis equal tight xy;
    xlabel('$y$','Interpreter','latex','FontSize',font_size);
    ylabel('$z$','Interpreter','latex','FontSize',font_size);
    cb=colorbar;
    titstr=sprintf('$\\epsilon_%d'' / U_b$',i);
    title(titstr,'Interpreter','latex','FontSize',font_size);
    set(gca,'FontSize',font_size,'TickLabelInterpreter','latex');
    xlim([0 h]);
    ylim([0 h]);
    clim([0 0.1]);
end

%% display reconstruction in 3D
figure(fig_offset+4);
clf;
showpart = 0;   
showsurf = 1;
showslice= 0;
hold on;

if showpart
    % cross-validation data points
    scale=0.02;
    plot3(pos_cv(1,:), pos_cv(2,:), pos_cv(3,:), 'ko', 'markerfacecolor', 'k', 'markersize', 4);
    hold on;
    % cross-validation as reference
    quiver3sc(pos_cv(1,:), pos_cv(2,:), pos_cv(3,:), ...
        vel_cv(1,:), vel_cv(2,:), vel_cv(3,:), scale, 'k-');
    % reconstructed velocity
    quiver3sc(pos_cv(1,:), pos_cv(2,:), pos_cv(3,:), ...
        up_interp(1,:), up_interp(2,:), up_interp(3,:), scale, 'b-');
end

if showsurf
    enst_hat  = V.QA * flow.tau_eta^2;
    enst_max  = max(enst_hat, [], 'all');  
    enst_levels= [.1];%[.2 .5]* enst_max;
    u_hat     = V.ux;
    h_surf  = [];
    for n = 1 : length(enst_levels)
        fv      = isosurfacend(x1m, x2m, x3m, enst_hat, enst_levels(n));
        fv_caps = isocapsnd(x1m, x2m, x3m, enst_hat, enst_levels(n));
        n_verts =size(fv.vertices,1);
        nc  = isocolorsnd(x1m, x2m, x3m, u_hat, fv.vertices);
        h_surf(n) = patch(fv, 'FaceColor', 'interp', ...
            'EdgeColor', 'none', ...
            'FaceVertexCData', nc);
        patch(fv_caps, 'EdgeColor', 'none', 'FaceColor', [.2 .2 .2]);
    end
end

if showslice
    c = 1;
    rx= [1 50];
    ry= [50];
    rz= [50];
    h_slice = slicen(ds.x1vec, ds.x2vec, ds.x3vec, ...
        ds.ui_recon(:,:,:,c), ...
        ds.x1vec(rx), ds.x2vec(ry), ds.x3vec(rz));
    set(h_slice, 'EdgeColor', 'none', 'FaceColor', 'interp');
end

axis equal xy;
xlim(ds.x1vec([1 end]));
ylim(ds.x2vec([1 end]));
zlim(ds.x3vec([1 end]));
view(30,-60);
camup([1 0 0]);
box on;
caxis([0 0.25]);
xlabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$x/h$', 'interpreter', 'latex', 'fontsize', font_size);
zlabel('$z/h$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
cb=colorbar;
colormap(parula);
title(cb,'$U/U_b$', 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);

%% display slice in 2D
figure(fig_offset+5);
clf;
c    = 1;
ix1  = 50;
ix3  = 50;%find(x3vec==0);
scale=2.5;
bg   = squeeze(ds.ui_recon(ix1,:,:,c));

% background
h = pcolor(ds.x2vec/flow.h, ds.x3vec/flow.h, bg');
set(h,'edgecolor', 'none', 'FaceColor', 'interp');
hold on;
% reconstructed vectors
rx=1:2:length(x1vec);
ry=1:2:length(x2vec);
rz=1:2:length(x3vec);
quiversc(x2m(ix1,ry,rz)/flow.h, ...
    x3m(ix1,ry,rz)/flow.h, ...
    ds.ui_recon(ix1,ry,rz,2), ...
    ds.ui_recon(ix1,ry,rz,3), scale, 'k-');

axis equal tight xy;
cb=colorbar;
colormap(parula);
xlim([0 1]);
ylim([0 1]);
title(cb,'$U/U_b$', 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);

xlabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$z/h$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Example script to plot velocity field from data assimilation challenge
% case 1

addpath([pwd '/../../']);
addpath([pwd '/../../../misc']);
makepath;

%% input parameters
dset                = 'DA_CASE01_TR/DA_CASE01_TR_ppp_0_050/CV10-SP/';
src_dir             = 'L:\DAChallenge\DA_CASE01_12092025\';
src_pat             = '%s/%s/epoch0/s%04d-Exact.mat';
%src_pat             = '%s/%s/s%04d-linear.mat';
tstep               = 24;

font_size           = 28;
fig_offset          = 10;
b_plot_velocity     = 1;
b_plot_pressure     = 1;
b_plot_vorticity    = 1;
b_plot_acceleration = 1;
b_plot_weights      = 0;

%% load reconstruction
src_file            = sprintf(src_pat, src_dir, dset, tstep);
fprintf('------------------------------------------------------------------\n');
fprintf('loading reconstruction from %s\n', src_file);
ds                  = load(src_file);

%% load grid
domain_lim          = ds.domain_lim;

% details of the grid for reconstructed velocity field
x1vec               = ds.x1vec;
x2vec               = ds.x2vec;
x3vec               = ds.x3vec;
n_grid              = [length(x1vec) length(x2vec) length(x3vec)];
[x1m,x2m,x3m]       = ndgrid(x1vec,x2vec,x3vec);

%% load velocity field
% velocity field sampled on particle tracks
xp_meas             = ds.xp{1};
up                  = ds.up{1};
n_p_recon           = size(xp_meas,2);
% flow reconstruction on grid
ui_recon            = ds.ui_recon;
% load metadata about the flow
flow                = ds.flow;

% divergence
ds.divu             = ds.vgt(:,:,:,1,1) + ds.vgt(:,:,:,2,2) + ds.vgt(:,:,:,3,3);
rms_divergence      = rms(ds.divu(:));

% vorticty and enstrophy
% vorticity
ds.omega = cat(4, ...
    ds.vgt(:,:,:,3,2)-ds.vgt(:,:,:,2,3), ...
    ds.vgt(:,:,:,1,3)-ds.vgt(:,:,:,3,1), ...
    ds.vgt(:,:,:,2,1)-ds.vgt(:,:,:,1,2));
ds.enstrophy = sum(ds.omega.^2,4);

% extract real-valued weights
%realweights = gpmodel.toNormalisedWeights(ds.weights);
%realweights = reshape(realweights, [gpmodel.n_x 3]);

%% cross-validation with reserved data points
% exclude near edges
% ok          = ds.xp_ref{1}(1,:) > 0.0025 & ds.xp_ref{1}(1,:) < 0.975;
% ds.xp_ref{1}= ds.xp_ref{1}(:,ok);
% ds.up_ref{1}= ds.up_ref{1}(:,ok);
% ds.ap_ref{1}= ds.ap_ref{1}(:,ok);

xp_cv       = ds.xp_ref{1};
up_cv       = ds.up_ref{1};
n_cv        = size(xp_cv,2);
x1vec       = ds.x1vec;
x2vec       = ds.x2vec;
x3vec       = ds.x3vec;
up_interp   = zeros(size(xp_cv));
u_dudx_interp=zeros(size(ds.xp{1}));
Ub11113     = zeros(1,1,1,1,3);
Ub11113(1)  = flow.U_bulk;
u_dudx      = sum(reshape(ds.ui_recon, [n_grid 1 3]) .* ds.vgt, 5);
%u_dudx      = sum(Ub11113 .* ds.vgt, 5);
ds.up_cross = nan(size(ds.xp_ref{1}));
for c=1:3
    ds.up_cross(c,:) = interpn(ds.x1vec, ds.x2vec, ds.x3vec, ...
        ds.ui_recon(:,:,:,c), ...
        ds.xp_ref{1}(1,:), ds.xp_ref{1}(2,:), ds.xp_ref{1}(3,:), 'spline');
    u_dudx_interp(c,:) = interpn(ds.x1vec, ds.x2vec, ds.x3vec, ...
        u_dudx(:,:,:,c), ...
        ds.xp{1}(1,:), ds.xp{1}(2,:), ds.xp{1}(3,:), 'spline');
end
ui_error    = ds.up_cross - up_cv;
%z_score     = ui_error ./ sqrt(ds.up_cross_uncertainty + ds.u_noise_var(:));
ui_error_rms= sqrt(mean(ui_error.^2, 2));
ui_mse      = mean(ui_error.^2,'all')*3;% 3 comes from sum over dimension 4
fprintf('cross-validation with %d points\n', n_cv);
fprintf('RMS error: %6.4f %6.4f %6.4f = %6.4f  m/s\n', ui_error_rms, sqrt(ui_mse));
fprintf('         : %6.4f %6.4f %6.4f = %6.4f U_bulk\n', ui_error_rms/flow.U_bulk, sqrt(ui_mse)/flow.U_bulk);
%fprintf('         : %6.4f %6.4f %6.4f = %6.4f sigma\n', ui_error_rms/gpmodel.noiseVariance.^0.5, sqrt(ui_mse/gpmodel.noiseVariance));

fprintf('RMS divergence: %g\n', rms_divergence);
fprintf('enstrophy:      %g\n', mean(ds.enstrophy,'all'));

%% acceleration statistics
a_corrected = 0.5 * ds.ap_recon + 0.5 * u_dudx_interp;
a_meas_rms  = rms(ds.ap{1}, 2);
a_recon_rms = rms(ds.ap_recon,2);
a_plus      = flow.u_tau^3/flow.nu;
R_a_ap      = zeros(3,3);
R_a_ududx   = zeros(3,3);
a_mixed     = u_dudx_interp;% ds.ap_recon;%ds.ac_recon*0.75 + ds.ap_recon*0.25;

for i = 1 : 3
    for j = 1 : 3
        R   = corrcoef(ds.ap{1}(i,:), ds.ap_recon(j,:));
        R_a_ap(i,j) = R(1,2);
        R   = corrcoef(ds.ap{1}(i,:), a_mixed(j,:));
        R_a_ududx(i,j) = R(1,2);
    end
end

fprintf('RMS acceleration: %6.3f %6.3f %6.3f m/s^2\n', a_meas_rms);
fprintf('                  %6.3f %6.3f %6.3f + units\n', a_meas_rms/a_plus);
fprintf('RMS model accn:   %6.3f %6.3f %6.3f m/s^2\n', a_recon_rms);
fprintf('                  %6.3f %6.3f %6.3f + units\n', a_recon_rms/a_plus);
%fprintf('RMS accn noise:   %6.3f %6.3f %6.3f m/s^2\n', sqrt(ds.a_noise_var));
%fprintf('                  %6.3f %6.3f %6.3f + units\n', sqrt(ds.a_noise_var)/a_plus);

fprintf('correlation between measured acceleration and model acceleration:\n')
disp(R_a_ap);
fprintf('correlation between measured acceleration and convective acceleration:\n')
disp(R_a_ududx);


%% extract autocorrelation of accn field
a_prime     = ds.a_recon - mean(ds.a_recon, [1 2 3]);
[~,lag1]    = xcorr(a_prime(:,1,1,1), a_prime(:,1,1,1), 'unbiased');
[~,lag2]    = xcorr(a_prime(1,:,1,2), a_prime(1,:,1,2), 'unbiased');
[~,lag3]    = xcorr(squeeze(a_prime(1,1,:,3)), squeeze(a_prime(1,1,:,3)), 'unbiased');
dx          = mean(diff(ds.x1vec));% same spacing in all directions
r1          = dx*lag1;
r2          = dx*lag2;
r3          = dx*lag3;
R11         = 0;
R22         = 0;
R33         = 0;
for i1 = 1 : n_grid(2)
    for i2 = 1 : n_grid(3)
        R11 = R11 + xcorr(a_prime(:,i1,i2,1), a_prime(:,i1,i2,1), 'unbiased');
    end
end
for i1 = 1 : n_grid(1)
    for i2 = 1 : n_grid(3)
        R22 = R22 + xcorr(a_prime(i1,:,i2,2), a_prime(i1,:,i2,2), 'unbiased');
        R33 = R33 + xcorr(squeeze(a_prime(i1,i2,:,3)), squeeze(a_prime(i1,i2,:,3)), 'unbiased');
    end
end
% normalise
R11 = R11/(n_grid(2)*n_grid(2));
R22 = R22/(n_grid(1)*n_grid(3));
R33 = R33/(n_grid(1)*n_grid(2));

%% acceleration autocorrelation
if b_plot_acceleration
    figure(fig_offset+1);
    clf;
    plot(r1/flow.eta, R11/max(R11), 'k.-', 'DisplayName', '$R_{11}$')
    hold on;
    plot(r2/flow.eta, R22/max(R22), 'r.-', 'DisplayName', '$R_{22}$')
    plot(r3/flow.eta, R33/max(R33), 'b.-', 'DisplayName', '$R_{33}$')
    pbaspect([4/3 1 1]);
    xlabel('$r/\eta$','Interpreter','latex')
    ylabel('$R_{ii}$','Interpreter','latex')
    set(gca,'fontsize',font_size,'ticklabelinterpreter','latex');
    xlim([-50 50])
end

%% display slice in 2D
if b_plot_velocity
    figure(fig_offset+2);
    clf;
    c   = 1;
    ix1 = 51;
    ix3 = 51;%find(x3vec==0);
    scale=1.5;
    bg   = squeeze(ds.ui_recon(ix1,:,:,c));
    
    % background
    clevels = linspace(-0.03,.27,11);
    h = contourf(ds.x2vec/flow.h, ds.x3vec/flow.h, bg', clevels, 'LineWidth',1.5);
    %h = pcolor(ds.x2vec/flow.h, ds.x3vec/flow.h, bg');
    %set(h,'edgecolor', 'none', 'FaceColor', 'interp');
    hold on;
    % reconstructed vectors
    rx=1:2:length(x1vec);
    ry=1:2:length(x2vec);
    rz=1:2:length(x3vec);
    quiversc(x2m(ix1,ry,rz)/flow.h, ...
        x3m(ix1,ry,rz)/flow.h, ...
        ds.ui_recon(ix1,ry,rz,2), ...
        ds.ui_recon(ix1,ry,rz,3), scale, 'k-', 'LineWidth', 1.5);
    
    axis equal tight xy;
    cb=colorbar;
    cmap=jet(10);%jet(10);
    cmap=cmap(:,:);
    colormap(cmap);
    caxis(clevels([1 end]));
    set(cb,'ytick',0:.06:.27);
    xlim([0 1]);
    ylim([0 1]);
    title(cb,'$u/U_b$', 'interpreter', 'latex', 'fontsize', font_size);
    set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
    
    xlabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
    ylabel('$z/h$', 'interpreter', 'latex', 'fontsize', font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
end

%% plot pressure field
if b_plot_pressure
    p = ds.p_recon - ds.p_recon(1); % pressure relative to (0,.1,.1)
    figure(fig_offset+3);
    clf;
    c   = 1;
    ix1 = 51;
    ix3 = 51;%find(x3vec==0);
    bg   = squeeze(p(ix1,:,:));
    
    % background
    clevels = linspace(-1.4,1.4,15);
    h = contourf(ds.x2vec/flow.h, ds.x3vec/flow.h, bg', clevels, 'LineWidth',1.5);
    %h = pcolor(ds.x2vec/flow.h, ds.x3vec/flow.h, bg', 'EdgeColor','none','FaceColor','interp');
    
    axis equal tight xy;
    cb=colorbar;
    cmap = [0 0 128; 0 0 255; 0 255 255; 255 255 255; 255 255 0; 255  0 0; 128 0 0]/255;
    %cmap=redblue(15);%brewermap(7,'RdBu');%jet(10);
    %cmap=cmap(:,:);
    colormap(cmap);
    caxis(clevels([1 end]));
    xlim([0 1]);
    ylim([0 1]);
    title(cb,'$p$ [Pa]', 'interpreter', 'latex', 'fontsize', font_size);
    set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
    set(cb, 'Ytick', clevels(1:2:end));
    
    xlabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
    ylabel('$z/h$', 'interpreter', 'latex', 'fontsize', font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
end

%% plot pressure in 3d
if b_plot_pressure
    figure(fig_offset+4);
    clf;
    bg = ds.p_recon;
    bg = ds.a_recon(:,:,:,1);
    bg = ds.enstrophy;
    %bg = Umean(:,:,:,1);
    %bg = squeeze(sum(abs(aweights).^2,1));
    %bg= (squeeze(pagenorm(gpmodel.kernelFactor)) > 0)*1;
    h_slice = slicen(ds.x1vec, ds.x2vec, ds.x3vec, bg, ds.x1vec([1 25 50 75 101]), ds.x2vec([50]), ds.x3vec([50]));
    %bg = afield(:,:,:,3);
    % h_slice = slicen(gpmodel.x1vec, gpmodel.x2vec, gpmodel.x3vec, ...
    %     bg, gpmodel.x1vec([1 64 128 192 256]), gpmodel.x2vec([128]), gpmodel.x3vec([128]));
    set(h_slice,'EdgeColor','none');
    axis equal tight xy;
    view(3);
    colorbar;
    xlabel('$x$','interpreter','latex');
    ylabel('$y$','interpreter','latex');
    zlabel('$z$','interpreter','latex');
    set(gca,'fontsize',font_size,'ticklabelinterpreter','latex')
    caxis([0 1000])
end

%% plot acceleration
if b_plot_acceleration
    figure(fig_offset+5);
    clf;
    
    [dpdy,dpdx,dpdz] = gradient(ds.p_recon/1e3, ds.x2vec, ds.x1vec, ds.x3vec);
    
    c   = 1;
    ix1 = 95;
    scale=.04;
    bg   = squeeze(ds.p_recon(ix1,:,:));%-squeeze(dpdz(ix1,:,:));
    
    % flow.tau_nu = flow.delta_nu^2/flow.nu;
    % bg   = squeeze(ds.enstrophy(ix1,:,:)) * flow.tau_nu^2 * 100;
    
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
        -dpdy(ix1,ry,rz), ...
        -dpdz(ix1,ry,rz), ...
        scale, 'k-');
    % acceleration field
    quiversc(x2m(ix1,ry,rz)/flow.h, ...
        x3m(ix1,ry,rz)/flow.h, ...
        ds.a_recon(ix1,ry,rz,2), ...
        ds.a_recon(ix1,ry,rz,3), ...
        scale, 'k-','color',[1 1 1]*.5);
    % measurement
    hold on;
    dx=mean(diff(ds.x1vec));
    ds.xp{1}=ds.xp{1}(:,1:ds.np);
    ds.up{1}=ds.up{1}(:,1:ds.np);
    ds.ap{1}=ds.ap{1}(:,1:ds.np);
    rng = abs(ds.xp{1}(1,:)-x1vec(ix1)) < dx;
    %plot(ds.xp{1}(2,rng)/flow.h, ds.xp{1}(3,rng)/flow.h, 'r.');
    quiversc(ds.xp{1}(2,rng)/flow.h, ds.xp{1}(3,rng)/flow.h, ...
             ds.ap{1}(2,rng), ds.ap{1}(3,rng), scale, 'g-');

    quiversc(ds.xp{1}(2,rng)/flow.h, ds.xp{1}(3,rng)/flow.h, ...
             u_dudx_interp(2,rng), u_dudx_interp(3,rng), scale, 'k-');
    
    axis equal tight xy;
    cb=colorbar;
    cmap=redblue;%jet(10);
    colormap(cmap);
    xlim([0 1]);
    ylim([0 1]);
    caxis([-1.4 1.4])
    title(cb,'$p$ [Pa]', 'interpreter', 'latex', 'fontsize', font_size);
    set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
    
    xlabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
    ylabel('$z/h$', 'interpreter', 'latex', 'fontsize', font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
end

%% plot vorticity field
figure(fig_offset+6);
if b_plot_vorticity
    clf;
    ix2 = 5; % y=2.1mm
    bg = sqrt(ds.enstrophy);
    
    pcolor(ds.x1vec/flow.h, ds.x3vec/flow.h, squeeze(bg(:,ix2,:))', 'EdgeColor', 'None', 'FaceColor', 'interp');
    hold on;
    rng = abs(ds.xp{1}(2,:) - ds.x2vec(ix2)) < dx;
    plot(ds.xp{1}(1,rng)/flow.h, ds.xp{1}(3,rng)/flow.h, 'k.');
    ds.pos0=ds.xp{1};
    rng0= abs(ds.pos0(2,:) - ds.x2vec(ix2)) < dx;
    plot(ds.pos0(1,rng0)/flow.h, ds.pos0(3,rng0)/flow.h, 'r.');
    
    axis equal tight xy;
    xlim([0 1]);
    ylim([0 1]);
    cb = colorbar;
    set(gca,'TickLabelInterpreter','latex','FontSize',font_size);
    xlabel('$x/h$', 'Interpreter','latex')
    ylabel('$z/h$', 'Interpreter','latex');
    set(gca,'xtick',0:.2:1,'ytick',0:.2:1);
    clim([0 120]);
    colormap jet;
end

%% plot weights
if b_plot_weights
    figure(fig_offset+8);
    clf;
    bg = sqrt(sum(realweights.^2,4));
    ix1= 32;
    
    h = pcolor(gpmodel.x2vec, gpmodel.x3vec, squeeze(bg(ix1,:,:))', 'EdgeColor', 'none');
    hold on;
    rng0 = abs(ds.pos0(1,:) - gpmodel.x1vec(ix1)) < dx;
    rng  = abs(ds.xp{1}(1,:)- gpmodel.x1vec(ix1)) < dx;
    plot(ds.xp{1}(2,rng), ds.xp{1}(3,rng), 'k.');
    plot(ds.pos0(2,rng0), ds.pos0(3,rng0), 'r.', 'MarkerFaceColor', 'r');
    
    axis equal tight xy;
    xlim([0 0.1]);
    ylim([0 0.1]);
end

%% compare acceleration
if b_plot_acceleration
    np          = ds.np;
    xp_meas     = ds.xp{1}(:,1:np);
    ap_meas     = ds.ap{1}(:,1:np);
    ap_recon    = ds.ap_recon(:,1:np);
    
    % fit a linear model of the form
    % fm(x,y) = p00 + p10*x + p01*y
    fm          = fit([ap_recon(:) u_dudx_interp(:)], ap_meas(:), 'poly11');

    figure(fig_offset+7);
    clf;
    for c = 1 : 3
        legstr = sprintf('$a_%d$', c);
        plot3(ap_recon(c,1:np)', u_dudx_interp(c,:)', ap_meas(c,1:np)', '.', 'DisplayName', legstr);
        hold on;
    end
    a_range = 1*[-1 -1 +1 +1]';
    ac_range= 5*[-1 +1 +1 -1]';
    legstr = sprintf('%0.3f(-\\nabla p + \\nu\\nabla^2 u) + %0.3f (u\\cdot\\nabla)u + %0.3f', fm.p10, fm.p01, fm.p00);
    patch(a_range, ac_range, fm(a_range,ac_range), [0;0;0;0], 'DisplayName', legstr)
    axis equal tight xy;
    view(3);
    xlabel('$-\nabla p + \nu\nabla^2 u$', 'Interpreter', 'latex', 'fontsize', font_size);
    ylabel('$u \cdot \nabla u$', 'Interpreter', 'latex', 'fontsize', font_size);
    zlabel('$a$', 'Interpreter', 'latex', 'fontsize', font_size);
    set(legend,'interpreter','latex','fontsize',font_size);
end

%% display reconstruction in 3D
if b_plot_velocity
    figure(fig_offset+10);
    clf;
    showvec   = 0;
    showslice = 1;
    
    if showvec
        % cross-validation data points
        scale=0.02;
        plot3(xp_cv(1,:), xp_cv(2,:), xp_cv(3,:), 'ko', 'markerfacecolor', 'k', 'markersize', 4);
        hold on;
        % cross-validation as reference
        quiver3sc(xp_cv(1,:), xp_cv(2,:), xp_cv(3,:), ...
            up_cv(1,:), up_cv(2,:), up_cv(3,:), scale, 'k-');
    end
    if showslice
        % reconstructed velocity
        quiver3sc(xp_cv(1,:), xp_cv(2,:), xp_cv(3,:), ...
            up_interp(1,:), up_interp(2,:), up_interp(3,:), scale, 'b-');
    end
    
    c = 1;
    rx= [1 50 101];
    ry= [100];
    rz= [100];
    h_slice = slicen(ds.x1vec, ds.x2vec, ds.x3vec, ...
        ds.ui_recon(:,:,:,c), ...
        ds.x1vec(rx), ds.x2vec(ry), ds.x3vec(rz));
    set(h_slice, 'EdgeColor', 'none', 'FaceColor', 'interp');
    
    axis equal xy;
    xlim(ds.x1vec([1 end]));
    ylim(ds.x2vec([1 end]));
    zlim(ds.x3vec([1 end]));
    view(30,-60);
    camup([1 0 0]);
    box on;
    xlabel('$x/h$', 'interpreter', 'latex', 'fontsize', font_size);
    ylabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
    zlabel('$z/h$', 'interpreter', 'latex', 'fontsize', font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    cb=colorbar;
    colormap(parula);
    title(cb,'$v/U_b$', 'interpreter', 'latex', 'fontsize', font_size);
    set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
end
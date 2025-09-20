addpath([pwd '/../shenfun'])
addpath(genpath([fileparts(mfilename('fullpath')) '/core']));

%% input parameters
src_dir         = 'L:\shenfun\Re180\';
simname         = 'Re180_128_192_192';
fig_dir         = ['article/tcf/downsample2x/360u/'];
correl_pat      = '%s/downsample2x/noise1/360u/epoch5/GPModel.mat';
%correl_pat      = '%s/UniformGridChannelFlowCorrelation.mat';
reference_pat   = '%s/Rij_GPModel500.mat';
font_size       = 20;
fig_offset      = 0;
x1plot          = -.9062;

mkdir(fig_dir);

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

%% load reference
reference_file  = sprintf(reference_pat, src_dir);
fprintf('loading reference data from %s\n', reference_file);
if exist('ref','var')==0
    ref         = load(reference_file);
else
    warning('using previously loaded reference field');
end
Rij_ref         = ref.Rij_mean;
Ui_ref          = ref.ui_mean;
x1vec           = ref.x1vec;
x2vec           = ref.x2vec;
x3vec           = ref.x3vec;  
n_x1            = size(Rij_ref,1);
n_x2            = size(Rij_ref,3);
n_x3            = size(Rij_ref,4);

%% load ChannelFlowCorrelation object
correl_file     = sprintf(correl_pat, src_dir);
if exist('correlation','var')==0
    fprintf('loading correlation from %s\n', correl_file);
    fs          = load(correl_file);
    correlation = fs.correlation;
else
    warning('using previously loaded correlation');
end
clear fs;
domain_size     = correlation.domain;

%% get correlation tensor
fprintf('interpolating correlation tensor... ')
[x1m,x2m,x3m]   = ndgrid(x1vec, x2vec, x3vec);
if exist('Rij_grid','var') == 0
    tic;
    Rij_grid    = correlation.covarianceTensor([1;0;0]*x1vec, [x1m(:) x2m(:) x3m(:)]', 1, 1, 'Exact', false);
    Rij_grid    = reshape(permute(Rij_grid, [2 4 1 3]), [length(x1vec) length(x1vec) length(x2vec) length(x3vec), 3, 3]);
    t_elapsed=toc;
    fprintf('%0.2f s, %0.0f interpolations/sec\n', t_elapsed, numel(Rij_grid)/t_elapsed);
else
    warning('using previously loaded correlation');
end
fprintf('done\n');

%% evaluate residual
Rij_res         = Rij_grid - Rij_ref;
vav             = @(f) trapz(x1vec, trapz(x1vec, trapz(x2vec, trapz(x3vec, f, 4), 3), 2), 1) / prod(domain_size([1 1 2 3]));
Rij_res_vav     = squeeze(vav(Rij_res.^2));
Rii_res_vav     = sum(Rij_res_vav,'all');

%% evaluate fourier transform
cospectrum_res  = fft(fft(Rij_res,[],3),[],4);
Ekk_res         = squeeze(mean(abs(cospectrum_res).^2, [1 2 5 6]));
clear cospectrum_res
cospectrum_ref  = fft(fft(Rij_ref,[],3),[],4);
Ekk_ref         = squeeze(mean(abs(cospectrum_ref).^2, [1 2 5 6]));
clear cospectrum_ref

%% get velocity variance
% estimate from two point statistics
rst_grid        = zeros(correlation.n_x(1), 3, 3);
rst_ref         = zeros(correlation.n_x(1), 3, 3);
rst_res         = zeros(correlation.n_x(1), 3, 3);
ix2_origin      = knnsearch(x2vec(:), 0, 'K', 1);
ix3_origin      = knnsearch(x3vec(:), 0, 'K', 1);

for ix1 = 1 : correlation.n_x(1)
    rst_res(ix1,:,:)  = squeeze(Rij_res(ix1, ix1, ix2_origin, ix3_origin, :, :));
    rst_ref(ix1,:,:)  = squeeze(Rij_ref(ix1, ix1, ix2_origin, ix3_origin, :, :));
    rst_grid(ix1,:,:) = squeeze(Rij_grid(ix1, ix1, ix2_origin, ix3_origin, :, :));
end

rst_point       = correlation.reynoldsStress([1;0;0].*x1vec);

rst_res_vav     = squeeze(trapz(x1vec, rst_res , 1)) / (x1vec(end) - x1vec(1));
rst_ref_vav     = squeeze(trapz(x1vec, rst_ref , 1)) / (x1vec(end) - x1vec(1));
rst_grid_vav    = squeeze(trapz(x1vec, rst_grid, 1)) / (x1vec(end) - x1vec(1));
rst_point_vav   = squeeze(trapz(x1vec, rst_point, 1)) / (x1vec(end) - x1vec(1));
tke_ref_vav     = 1/2* trace(rst_ref_vav);
tke_grid_vav    = 1/2* trace(rst_grid_vav);
tke_res_vav     = 1/2* trace(rst_res_vav);
tke_point_vav   = 1/2* trace(rst_point_vav);

Rij_resnorm_x1x1 = squeeze(mean(Rij_res.^2, [3 4]));
Rij_resnorm_x2x3 = squeeze(mean(Rij_res.^2, [1 2 5 6]));

variance_error  = trace(squeeze(mean(abs(rst_point-rst_grid),1)))/3;

%% normalise variance
% normalise variance
ui_var_ref      = [rst_ref(:,1,1), rst_ref(:,2,2), rst_ref(:,3,3)];
tke_ref         = sum(ui_var_ref)/2;
rdf_x2          = 1-abs(x2vec)/(domain_size(2)/2);
rdf_x3          = 1-abs(x3vec)/(domain_size(3)/2);

Rij_res_hat     = Rij_res;
% variance contribution
Rij_res_hat     = Rij_res_hat ./ sqrt(reshape(ui_var_ref, [n_x1 1 1 1 3 1]));
Rij_res_hat     = Rij_res_hat ./ sqrt(reshape(ui_var_ref, [1 n_x1 1 1 1 3]));
% cut out bottom
Rij_res_hat(1,:)=0;
Rij_res_hat(:,1,:)=0;
% number density contribution
Rij_res_hat     = Rij_res_hat .* reshape(rdf_x2, [1 1 n_x2 1 1 1]) ...
                              .* reshape(rdf_x3, [1 1 1 n_x3 1 1]);
% cut out bottom
%Rij_res_hat     = Rij_res_hat(2:end,2:end,:,:,:,:);


%% report residual
fprintf('RMS error in Rij^+: %g\n', sqrt(Rii_res_vav)/flow.u_tau^2);
disp(sqrt(Rii_res_vav)/flow.u_tau^2);
fprintf('%g\t', sqrt(Rij_res_vav(:)')/flow.u_tau^2);
fprintf('\n');
fprintf('L1 norm of error in variance:\n');
fprintf('|Rij(x,x) - <ui(x)uj(x)>| = %g = %g u_tau^2\n', variance_error, variance_error/flow.u_tau^2);
fprintf('systematic error in Reynolds stress:\n');
disp(rst_res_vav/flow.u_tau^2);
fprintf('mean TKE: %g\n', tke_grid_vav/flow.u_tau^2);
fprintf('ref. TKE: %g\n', tke_ref_vav/flow.u_tau^2);
fprintf('err. TKE: %g\n', tke_res_vav/flow.u_tau^2);
fprintf('excess KE:%g\n', (tke_grid_vav-tke_point_vav)/flow.u_tau^2);

%% check: is variance zero at wall?
iwall           = find(x1vec == correlation.xwall);
fprintf('|Rij(-h,x,y,z)| = %g\n', norm(Rij_res(iwall,:)));
fprintf('|Rij(x,-h,y,z)| = %g\n', norm(squeeze(Rij_res(:,iwall,:)), 'fro') );

%% report for log
fprintf('%s\t', correl_file);
fprintf('0\t');
fprintf('0\t');
fprintf('%e\t', correlation.noiseVariance);
fprintf('%g\t', sqrt(Rij_res_vav(:)')/flow.u_tau^2);
fprintf('%g\t', sqrt(Rii_res_vav)/flow.u_tau^2);
fprintf('%g\t', tke_res_vav/flow.u_tau^2);
fprintf('\n');

%% error in cospectrum
figure(fig_offset+1);
clf;
imagesc(fftshift(correlation.k2vec), fftshift(correlation.k3vec), fftshift((Ekk_res)./Ekk_ref)');
cb = colorbar;

caxis([0 1]);

title('Relative error in cospectrum');
axis tight xy;
xlabel('$k_1 h$','interpreter','latex','fontsize',font_size);
ylabel('$k_3 h$','interpreter','latex','fontsize',font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
set(gcf,'Filename',[fig_dir 'Rij_error_spectrum.fig']);

%% plot two point correlation in x1 x1' plane
figure(fig_offset+2);
clf;
%layout=tiledlayout(2,3,'TileSpacing','compact','Padding','compact');
clevel = (-1:.1:1)*1;
for i = 1 : 3
    for j = i : 3
        nexttile;
        Rij_plot_slice = Rij_res(:,:,ix2_origin,ix3_origin,i,j) / flow.u_tau^2;
        Rij_ref_slice  =  Rij_ref(:,:,ix2_origin,ix3_origin,i,j) / flow.u_tau^2;
        S=pcolor(x1vec, x1vec, Rij_plot_slice);
        hold on;
        %[C,h] = contour(x1vec, x1vec, Rij_plot_slice, clevel, 'color', 'k', 'LineStyle', '--');
        %[C,h] = contour(x1vec, x1vec, Rij_ref_slice, clevel, 'color', 'k', 'LineStyle', '-');

        set(S,'FaceColor','interp','EdgeColor','none')
        axis equal tight xy;

        caxis(clevel([1 end]));
        cb=colorbar;
        titstr=sprintf('$\\Delta R_{%d%d}^+$',i,j);
        %titstr=sprintf('$\\Delta R_{%d%d}^+$',1,1);
        title(cb,titstr,'interpreter','latex','fontsize',20);
        set(cb,'TickLabelInterpreter','latex','fontsize',20);
        xlim([-1 0]);
        ylim([-1 0]);
        xlabel('$x_1/h$','interpreter','latex','fontsize',20);
        ylabel('$x_1''/h$','interpreter','latex','fontsize',20);
        set(gca,'TickLabelInterpreter','latex','fontsize',20);
    end
end
colormap redblue;
set(gcf,'Filename',[fig_dir 'Rij_x1x1_error.fig']);

%% plot Reynolds stress
figure(fig_offset+3);
clf;
%yplus =  (x1vec+flow.h)/flow.delta_nu;
yplus = x1vec/flow.h;%
cmap     = colororder('default');
cmap(4,:)=0;

tagpat   = {'Ref. $\\overline{u_%d u_%d}$', '$R_{%d%d}(\\mathbf{x},\\mathbf{x})$', 'Noisy $\\overline{u_%d u_%d}$'};
marker   = {'-', 'x', '--'};
rst_ary  = {rst_ref, rst_grid, rst_point};

for plt=1:3
    % reference reynolds stresses
    plot(yplus, rst_ary{plt}(:,1,1)/flow.u_tau^2, marker{plt}, ...
        'Color', cmap(1,:), 'LineWidth', 1.5, 'DisplayName', sprintf(tagpat{plt}, 2,2));
    hold on;
    plot(yplus, rst_ary{plt}(:,2,2)/flow.u_tau^2, marker{plt}, ...
        'Color', cmap(2,:), 'LineWidth', 1.5, 'DisplayName', sprintf(tagpat{plt}, 1,1));
    plot(yplus, rst_ary{plt}(:,3,3)/flow.u_tau^2, marker{plt}, ...
        'Color', cmap(3,:), 'LineWidth', 1.5, 'DisplayName', sprintf(tagpat{plt}, 3,3));
    plot(yplus, rst_ary{plt}(:,1,2)/flow.u_tau^2, marker{plt}, ...
        'Color', cmap(4,:), 'LineWidth', 1.5, 'DisplayName', sprintf(tagpat{plt}, 1,2));
end

pbaspect([4/3 1 1]);
ylim([-1 7.5]);
xlim(yplus([1 end]));

%set(gca,'xscale','log');
xlabel('$x_2/h$', 'interpreter', 'latex', 'fontsize', 20);
ylabel('$\langle u_i u_j\rangle^+$', 'interpreter', 'latex', 'fontsize', 20);
set(gca,'ticklabelinterpreter','latex','fontsize',20);
set(legend,'interpreter','latex','fontsize',20, 'NumColumns', 3);
set(gcf,'Filename',[fig_dir 'RST_profile.fig']);

%% plot Reynolds stress profile error
figure(fig_offset+4);
clf;
%yplus = (x1vec+flow.h)/flow.delta_nu;
yplus = x1vec/flow.h;
marker= 'o-';
tag   = ', $\rho_p = (19\delta_\nu)^{-3}$';
rst_point_res=rst_grid-rst_ref;
tke_point_res=1/2*(rst_point_res(:,1,1)+rst_point_res(:,2,2)+rst_point_res(:,3,3));
cmap  = brewermap(6,'Dark2');

% residual in reynolds stresses
plot(yplus, rst_point_res(:,1,1)/flow.u_tau^2, marker, ...
    'Color', cmap(1,:), 'LineWidth', 1.5, 'DisplayName', [' $\langle u_2^2 \rangle$' tag]);
hold on;
plot(yplus, rst_point_res(:,2,2)/flow.u_tau^2, marker, ...
    'Color', cmap(2,:), 'LineWidth', 1.5, 'DisplayName', [' $\langle u_1^2 \rangle$' tag]);
plot(yplus, rst_point_res(:,3,3)/flow.u_tau^2, marker, ...
    'Color', cmap(3,:), 'LineWidth', 1.5, 'DisplayName', [' $\langle u_3^2 \rangle$' tag]);
plot(yplus, tke_point_res/flow.u_tau^2, marker, ...
    'Color', 'k', 'LineWidth', 1.5, 'DisplayName', [ ' $\langle k \rangle$' tag]);

pbaspect([4/3 1 1]);
ylim([-1 1]*.25);
xlim(yplus([1 end]));

plot(yplus([1 end]), [ 0 0]*1e-4/flow.u_tau^2, 'k--', 'handlevisibility','off')

xlabel('$x_2/h$', 'interpreter', 'latex', 'fontsize', 20);
ylabel('$\Delta\langle u_i u_j\rangle / u_\tau^2$', 'interpreter', 'latex', 'fontsize', 20);
set(gca,'ticklabelinterpreter','latex','fontsize',20);
set(legend,'interpreter','latex','fontsize',20, 'NumColumns', 1);
set(gcf,'Filename', [fig_dir 'RST_profile_error.fig']);


%% plot velocity covariance in wall-parallel plane
figure(fig_offset+5);
clf;
ix1             = knnsearch(x1vec(:), x1plot);
ix1p            = ix1;
i               = 2;
j               = 2;
clevel          = setdiff(-1 : 0.1 : 1, 0)*8;

Rij             = squeeze(Rij_grid(ix1p, ix1,:,:,i,j));
Rij             = Rij / flow.u_tau^2;

S = pcolor(x2vec, x3vec, Rij');
hold on;
contour(x2vec, x3vec, Rij', clevel, 'k', 'linewidth', 1);
set(S,'Edgecolor','none','facecolor','interp');
axis equal tight xy;
colorbar;
caxis(clevel([1 end]))
colormap redblue;
xlabel('$x/h$', 'interpreter', 'latex','fontsize',font_size);
ylabel('$z/h$', 'interpreter', 'latex','fontsize',font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
set(gcf,'Filename', [fig_dir 'R22_x2x3_error.fig']);

%% plot streamwise wall normal correlation
Rij_plot    = {'Rij_grid', 'Rij_res'};
figname     = {'R22_x1x2.fig', 'R22_x1x2_error.fig'};
clim_range  = [8 0.5];

for plt = 1 : 2
    %% what to plot
    Rij_x1x2    = squeeze(eval([Rij_plot{plt} '(ix1p,:,:,ix3_origin,i,j)'])) / flow.u_tau^2;
    Rij_x1x2_ref=squeeze(      Rij_ref(ix1p,:,:,ix3_origin,i,j)) / flow.u_tau^2;
    clevel      = setdiff(-1 : 0.1 : 1, [])*clim_range(plt);

    %% create figure
    figure(fig_offset+5+plt);
    clf;
    %tiledlayout(1,3);
    %nexttile(1:2);
    S_plot      = pcolor(x2vec, x1vec, Rij_x1x2);
    hold on;
    [C,h_contour]=contour(x2vec, x1vec, Rij_x1x2, clevel);
    if plt==1
        [Cref,h_contour_ref]=contour(x2vec, x1vec, Rij_x1x2_ref, clevel);
    end
    %[~,h0]=contour(x2vec, x1vec, Rij, [0 0]);
    
    set(h_contour, 'Color', 'k', 'linewidth', 1, 'linestyle', '--')
    set(h_contour_ref, 'Color', 'k', 'linewidth', 1, 'linestyle', '-')
    %set(h0,'color', 'k', 'linewidth', 1, 'linestyle', '-')
    set(S_plot, 'EdgeColor', 'none', 'FaceColor', 'interp');
    hold on;
    plot(0, x1vec(ix1p), 'ro', 'MarkerFaceColor', 'r');
    plot([x2vec([1 end])], x1vec(ix1p)*[1 1], 'r-')
    box on;
    axis equal tight xy;
    caxis(clevel([1 end]))
    colormap(brewermap(64,'Blues'));
    caxis([0 8]);
    cb= colorbar;
    %titstr=sprintf('$\\Delta R_{11}^+(%.2f,x_2'',x_1'',0)$',  x1vec(ix1p));
    %title(cb,titstr,'interpreter','latex','fontsize',font_size);
    title(cb,'$R_{11}^+(\mathbf{x},\mathbf{x}'')$','interpreter','latex','fontsize',font_size);
    xlabel('$x_1''/h$','interpreter','latex','fontsize',font_size);
    ylabel('$x_2''/h$','interpreter','latex','fontsize',font_size);
    set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
    set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
    %set(cb,'Ticks',(-1:0.5:1)*clim_range(plt))
    set(cb,'Ticks',0:2:8);
    set(gcf,'Filename', [fig_dir figname{plt}]);
end

%% plot residual average in x1-x1 plane
figure(fig_offset+9);
clf;
%imagesc(x1vec, x1vec, sqrt(Rij_resnorm_x1x1')/flow.u_tau^2);
%imagesc(x1vec, x1vec, sqrt(Rij_resnorm_x1x1')/flow.u_tau^2);
layout=tiledlayout('flow');
for i = 1 : 3
    for j = i : 3
        nexttile;
        titstr=sprintf('$R_{%d%d}$',i,j);
        res_hat=sqrt(Rij_resnorm_x1x1(:,:,i,j));
        res_hat=res_hat./sqrt(ui_var_ref(:,i)*ui_var_ref(:,j)');
        res_hat(1,:)=0;
        res_hat(:,1)=0;
        %res_hat(end,:)=res_hat(end,:)/2;
        %res_hat(:,end)=res_hat(:,end)/2;
        imagesc(x1vec, x1vec, res_hat');

        axis equal tight xy;
        colormap parula;
        cb=colorbar;

        title(titstr,'interpreter','latex','fontsize',font_size);
        xlabel('$x_1/h$','interpreter','latex','fontsize',font_size);
        ylabel('$x_1''/h$','interpreter','latex','fontsize',font_size);
        set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
        set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
        set(gcf,'Filename', [fig_dir 'Rij_resnorm_x1x1.fig']);
        %title(cb,'$\| \Delta R_{ij}^+ \|$', 'interpreter','latex','fontsize',font_size);
    end
end

%% plot residual average in x2-x3 plane
figure(fig_offset+10);
clf;
imagesc(x2vec, x3vec, log10(Rij_resnorm_x2x3'/flow.u_tau^2));
axis equal tight xy;
colormap parula;
cb=colorbar;

title(cb,'$\log_{10}\| \Delta R_{ij}^+ \|^2$', 'interpreter','latex','fontsize',font_size);
xlabel('$x_2/h$','interpreter','latex','fontsize',font_size);
ylabel('$x_3/h$','interpreter','latex','fontsize',font_size);
set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
set(gcf,'Filename', [fig_dir 'Rij_resnorm_x2x3.fig']);

%% plot profile 
figure(fig_offset+11);
clf;
c   = 2;
ix3 = find(x3vec==0);
ix1 = knnsearch(x1vec(:), x1plot);
ix1_range=knnsearch(x1vec(:), [-0.95 -.9 -.5 0]')';

for ix1 = ix1_range
    legstr = sprintf('$x_1=x_1''=%+0.2fh$', x1vec(ix1));
    plot(x2vec, squeeze(Rij_ref(ix1,ix1,:,ix3,c,c)), 'k-', ...
        'linewidth', 2, 'HandleVisibility','off');%'displayname', legstr, 'linewidth', 2)
    hold on;
    plot(x2vec, squeeze(Rij_grid(ix1,ix1,:,ix3,c,c)), '+-', 'displayname', legstr)
end
set(legend,'interpreter','latex','fontsize',font_size)
xlabel('$x_2/h$','interpreter','latex','fontsize',font_size)
ylabel('$R_{22}(x_1,x_1'',x_2,0)$','interpreter','latex','fontsize',font_size)

return;
%% plot correlation in 3D
figure(fig_offset+8);
clf;

ix1p = knnsearch(x1vec(:), x1plot);
i    = 2;
j    = 2;
Ruv  = squeeze(Rij_grid(ix1p,:,:,:,i,j)) / flow.u_tau^2;

plot3(0, x1vec(ix1p), 0, 'co', 'MarkerSize', 6, 'MarkerFaceColor', 'c');
hold on;

clevel = linspace(-8,8,21);
h_p = [];
n_levels = length(clevel);
cmap = redblue(n_levels);

for n = []% 1 : n_levels
    hs = isosurface(x2vec, x1vec, x3vec, Ruv, clevel(n));
    p  = patch(hs);
    p.FaceColor = cmap(n,:);
    p.EdgeColor = 'none';
    p.FaceAlpha = 0.2;
    h_p(n) = p;
    hold on;
end

ix2slice = 1 : 8 : length(x2vec);
ix3slice = 1 : 4 : length(x3vec);
h_slice_x = slice(x2vec, x1vec, x3vec, Ruv, x2vec(ix2slice), [], []);
h_slice_z = slice(x2vec, x1vec, x3vec, Ruv, [], [], 0);
set([h_slice_x; h_slice_z], 'edgecolor', 'none', 'facecolor', 'interp');
h_contour=contourslice(x2vec, x1vec, x3vec, ...
    Ruv, x2vec(ix2slice), [], 0, ...
    clevel);
set(h_contour, 'facecolor', 'none', 'edgecolor', 'k', 'linewidth', 1);
set(h_slice_x,'FaceAlpha',0.8);

axis equal tight xy;
caxis(clevel([1 end]));
colormap(redblue);
cb=colorbar;
ylim(x1vec([1 end]));
xlim(x2vec([1 end]));
zlim(x3vec([1 end]));
box on;
xlabel('$x/h$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
zlabel('$z/h$', 'interpreter', 'latex', 'fontsize', font_size);
title(cb,'$R_{uu}^+$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
view(30,135);
camup([0 1 0]);
set(gcf,'Filename', [fig_dir 'R22_volume_error.fig']);

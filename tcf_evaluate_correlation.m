%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% accumulate training data from ChannelFlowCorrelation objects to
% reconstruct the two point correlation and mean flow from multiple
% datasets
addpath([pwd '/../shenfun']);
makepath;

%% input parameters
if isunix
    src_dir     = '/scratch/jml1g18/tcf/Re180/';
else
    src_dir     = 'L:\shenfun\Re180\';
end
dset            = 'downsample32x';
simname         = 'Re180_128_192_192';
correl_pat      = '%s/%s/noise0/CFC_50000_60000_100_Pad_Weight01.mat';
b_noslip        = true;    % enforce no slip boundary condition?
b_solenoidal    = true;    % enforce mass continuity?
n_posdef_iter   = 3000;     % number of iterations to enforce positive definite condition (0 to disable)
pgtol           = 1e-8;     % tolerance on objective function gradient
b_save          = true;     % save to file after?
b_check_continuity=false;   %check continuity condition afterwards?
b_resolvent     = false;     % use resolvent analysis?
font_size       = 20;
fig_offset      = 0;
x1plot          = -.92;
if ~isempty(getenv('DATASET'))
    dset        = getenv('DATASET');
end 

%% start pool
pool            = gcp('nocreate');
delete(pool);
if isempty(pool)
    pool        = parpool('Threads');
end

%% get simulation information from particle file
sim_file        = sprintf('%s/%s.h5', src_dir, simname);
fprintf('loading simulation from %s\n', sim_file);
info            = shenfun_read_parameters(sim_file);
flow            = info.flow;

%% load ChannelFlowCorrelation object
correl_file     = sprintf(correl_pat, src_dir, dset);
fprintf('loading correlation from %s\n', correl_file);
if exist('correlation','var')==0
    fs              = load(correl_file);
    correlation     = fs.correlation;
else
    warning('using previously loaded correlation object');
end
x1prime         = correlation.x1prime;
x1vec           = correlation.x1vec;
x2vec           = correlation.x2vec;
x3vec           = correlation.x3vec;

%% fit mean flow and velocity variance
lambdaU         = 1e-14;
correlation.nu  = flow.nu;

Ui_fit          = correlation.fitMeanFlow(lambdaU);
uiuj_ref        = correlation.fitReynoldsStress(lambdaU);

%% fit two point velocity correlation
%lambdaR         = .5e-2;%1e-1;
lambdaR         = 1;
if b_resolvent
    % create Reynolds-Tiederman eddy viscosity model
    % Equation (2.1) of Madhusudanan 2019
    kappa       = 0.426;
    A           = 25.4; % constants come from del Alamo and Jimenez 2006
    Re_tau      = 180;
    nuT_fun     = @(z) CessEddyViscosity(z, flow.h, Re_tau, A, kappa);

    [Rij_grid,rdf_grid,rdf_yz,rdf_xx] = correlation.fitResolvent(201, n_posdef_iter, nuT_fun, pgtol);
else
    [Rij_grid,rdf_grid,rdf_yz,rdf_xx] = correlation.fit(b_solenoidal, b_noslip, n_posdef_iter, pgtol);
end

%% save
if b_save
    fprintf('Saving to %s\n', correl_file);
    fs.correlation = correlation;
    save(correl_file, '-struct', 'fs','-v7.3');
    fprintf('done\n');
else
    warning('result was not saved');
end

%% check imaginary part
fprintf('imag Rij = %g\n', norm(imag(Rij_grid(:))));
fprintf('real Rij = %g\n', norm(real(Rij_grid(:))));
Rij_grid        = real(Rij_grid);

%% check: is variance zero at wall?
iwall           = find(x1prime == correlation.xwall);
fprintf('|Rij(-h,x,y,z)| = %g\n', norm(Rij_grid(iwall,:)));
fprintf('|Rij(x,-h,y,z)| = %g\n', norm(squeeze(Rij_grid(:,iwall,:)), 'fro') );

return;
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

%% check enforcement of continuity condition (slow)
if b_check_continuity
    fprintf('evaluating gradient of correlation tensor ... ')
    % evaluate x1 gradients with spline
    [x1m,x2m,x3m]   = ndgrid(x1vec, x2vec, x3vec);
    dRij_dx1        = correlation.covarianceTensor([1;0;0]*x1vec, [x1m(:) x2m(:) x3m(:)]', 1, 1, [0 0 0 1 0 0]);
    dRij_dx1        = reshape(permute(dRij_dx1, [2 4 1 3]), [correlation.n_x, 3, 3]);
    % evaluate x1' gradients with spline
    dRij_dx1p       = correlation.covarianceTensor([1;0;0]*x1vec, [x1m(:) x2m(:) x3m(:)]', 1, 1, [1 0 0 0 0 0]);
    dRij_dx1p       = reshape(permute(dRij_dx1p, [2 4 1 3]), [correlation.n_x, 3, 3]);
    % evaluate x2,x3 gradients spectrally
    dRij_dx2        = ifft(1i * reshape(correlation.k2vec, [1 1 correlation.n_x(3) 1]) .* fft(Rij_grid, [], 3), [], 3, 'symmetric');
    dRij_dx3        = ifft(1i * reshape(correlation.k3vec, [1 1 1 correlation.n_x(4)]) .* fft(Rij_grid, [], 4), [], 4, 'symmetric');
    % evaluate divergence
    dRij_dxj        = dRij_dx1(:,:,:,:,:,1) + dRij_dx2(:,:,:,:,:,2) + dRij_dx3(:,:,:,:,:,3);
    dRij_dxi        =-dRij_dx1p(:,:,:,:,1,:)+ dRij_dx2(:,:,:,:,2,:) + dRij_dx3(:,:,:,:,3,:);
    fprintf('done\n');
    fprintf('continuity error: |dRij/dxj| = %g\n', norm(dRij_dxj(:)));
    fprintf('continuity error: |dRij/dxi| = %g\n', norm(dRij_dxi(:)));
    fprintf('typical gradient: ');
    fprintf('|dRij/dx1|  = %g, ', norm(dRij_dx1(:)));
    fprintf('|dRij/dx1''| = %g, ', norm(dRij_dx1p(:)));
    fprintf('|dRij/dx2|  = %g, ', norm(dRij_dx2(:)));
    fprintf('|dRij/dx3|  = %g\n', norm(dRij_dx3(:)));
    clear dRij_dx1 dRij_dx2 dRij_dx3 dRij_dxj dRij_dxi dRij_dx1p
end

%% plot pair density in x1'-x1 plane
ix2_origin      = knnsearch(correlation.x2vec(:), 0, 'K', 1);
ix3_origin      = knnsearch(correlation.x3vec(:), 0, 'K', 1);
pairdensity     = rdf_grid(:, :, ix2_origin, ix3_origin);

figure(1);
clf;
subplot(2,2,1);
imagesc(x1vec, x1vec, pairdensity')
axis equal tight xy;
cb=colorbar;
xlabel('$x_1''$','Interpreter','latex','fontsize',font_size);
ylabel('$x_1$','Interpreter','latex','fontsize',font_size);
title('$P(x_1'', x_1, 0, 0)$', 'Interpreter','latex','FontSize',font_size);
set(gca,'TickLabelInterpreter','latex','FontSize',font_size);
colormap parula

subplot(2,2,2);
imagesc(x1vec, x1vec, rdf_xx')
axis equal tight xy;
cb=colorbar;
xlabel('$x_1''$','Interpreter','latex','fontsize',font_size);
ylabel('$x_1$','Interpreter','latex','fontsize',font_size);
title('$P(x_1'', x_1)$', 'Interpreter','latex','FontSize',font_size);
set(gca,'TickLabelInterpreter','latex','FontSize',font_size);
colormap parula

% plot pair density in x2-x3 plane
subplot(2,2,3:4);
ix1p = knnsearch(x1vec(:), x1plot);
titstr = sprintf('$P(%0.2f, %0.2f, x_2, x_3)$', x1vec(ix1p), x1vec(ix1p));

imagesc(x2vec, x3vec, squeeze(rdf_grid(ix1p,ix1p,:,:))');
axis equal tight;
xlabel('$x_2$','Interpreter','latex','fontsize',font_size);
ylabel('$x_3$','Interpreter','latex','fontsize',font_size);
title(titstr, 'Interpreter','latex','FontSize',font_size);
set(gca,'TickLabelInterpreter','latex','FontSize',font_size);
cb=colorbar;
colormap parula

%% plot Reynolds stres
figure(3);
clf;
% normal reynolds stresses
plot(x1vec, uiuj_mean(:,1,1)/flow.u_tau^2, 'bx-', 'DisplayName', '$vv$');
hold on;
plot(x1vec,  uiuj_ref(:,1,1)/flow.u_tau^2, 'bo-', 'HandleVisibility', 'off')

plot(x1vec, uiuj_mean(:,2,2)/flow.u_tau^2, 'rx-', 'DisplayName', '$uu$');
plot(x1vec,  uiuj_ref(:,2,2)/flow.u_tau^2, 'ro-', 'HandleVisibility', 'off')

plot(x1vec, uiuj_mean(:,3,3)/flow.u_tau^2, 'gx-', 'DisplayName', '$ww$');
plot(x1vec,  uiuj_ref(:,3,3)/flow.u_tau^2, 'go-', 'HandleVisibility', 'off')

% reynolds shear stress
plot(x1vec, uiuj_mean(:,2,1)/flow.u_tau^2, 'kx-', 'DisplayName', '$uv$');
plot(x1vec,  uiuj_ref(:,2,1)/flow.u_tau^2, 'ko-', 'HandleVisibility', 'off')

%plot(x1vec, uiuj_mean(:,1,2)/flow.u_tau^2, 'ko-', 'DisplayName', '$vu$');

% spanwise stresses - should be zero
plot(x1vec, uiuj_mean(:,2,3)/flow.u_tau^2, 'cx-', 'DisplayName', '$uw$');
plot(x1vec, uiuj_mean(:,3,2)/flow.u_tau^2, 'mx-', 'DisplayName', '$wu$');
ylim([-1 8]);

pbaspect([4/3 1 1]);
xlabel('$y/h$', 'interpreter', 'latex', 'fontsize', 20);
ylabel('$\langle u_i u_j\rangle^+$', 'interpreter', 'latex', 'fontsize', 20);
set(gca,'ticklabelinterpreter','latex','fontsize',20);
set(legend,'interpreter','latex','fontsize',20);
set(gcf,'FileName','RST_profile.fig');

%% plot two point correlation at x2=x3=0
figure(4);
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
set(gcf,'FileName','Rij_x1x1_plane.fig');

%% plot velocity covariance in wall-parallel plane
figure(5);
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
set(gcf,'FileName','R22_x2x3_plane.fig');

%% plot streamwise wall normal correlation
figure(6);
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
set(gcf,'FileName','R22_x1x2_plane.fig');

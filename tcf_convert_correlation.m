%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% convert two point correlation obtained from gridded data to
% ChannelFlowCorrelation object
makepath;

%% input parameters
src_dir         = 'L:\shenfun\Re180\';
simname         = 'Re180_128_192_192';
eulerian_pat    = '%s/%s_correlation_lag%06d.mat';
lagrangian_pat  = '%s/UniformGridChannelFlowCorrelation.mat';
delta_iter      = 0;
font_size       = 20;

b_apply_translation_symmetry    = 1;
b_apply_reflection_symmetry_x1  = 1;
b_apply_reflection_symmetry_x3  = 1;

%% load Eulerian two-point correlation
euler_file      = sprintf(eulerian_pat, src_dir, simname, delta_iter);
fprintf('loading correlation from %s\n', euler_file);
if exist('euler','var') == 0
    euler           = load(euler_file);
end

%% full simulation domain size
H               = euler.domain(1);
L               = euler.domain(2);
W               = euler.domain(3);

%% truncate two-point correlation
L_truncated     = L/6;
W_truncated     = euler.x3vec(end);
ix2             = find(abs(euler.x2vec) <= L_truncated);
ix3             = find(abs(euler.x3vec) <= W_truncated);
x1prime         = euler.x1prime;                                                
x1vec           = euler.x1vec;
x2vec           = euler.x2vec(ix2);
x3vec           = euler.x3vec(ix3);
Rij_mean        = euler.Rij_mean(:,:,ix2,ix3,:,:);
ui_mean         = euler.ui_mean;
%ui_var          = euler.ui_var;


%% enforce translation symmetry of two point correlation
% Rij(x1', x1, x2, x3) = Rji(x1, x1', -x2, -x3)
if b_apply_translation_symmetry
    fprintf('enforcing translation symmetry:\n');
    [flipx1,dx1]    = knnsearch(x1vec(:), -x1vec(:), 'K', 1);
    [flipx1p,dx1p]  = knnsearch(x1prime(:),-x1prime(:), 'K', 1);
    [flipx2,dx2]    = knnsearch(x2vec(:), -x2vec(:), 'K', 1);
    [flipx3,dx3]    = knnsearch(x3vec(:), -x3vec(:), 'K', 1);
    for i = 1 : 3
        for j = 1 : 3
            Rji     = permute(Rij_mean(:,:,flipx2,flipx3,j,i), [2 1 3 4]);
            fprintf('error in R%d%d translation symmetry: %g\n', i, j, norm((Rij_mean(:,:,:,:,i,j) - Rji),'fro'))
            Rij_mean(:,:,:,:,i,j) = (Rij_mean(:,:,:,:,i,j) + Rji)/2;
        end
    end
end

%% enforce reflection symmetry in x3=0
if b_apply_reflection_symmetry_x3
    fprintf('enforcing reflection symmetry in x3:\n');
    for i = 1 : 3
        for j = 1 : 3
            sgn = (1 - 2*(j == 3)) * (1 - 2*(i == 3)); 
            Rij_mean(:,:,:,:,i,j) = ...
                1/2*(Rij_mean(:,:,:,:,i,j) + sgn*Rij_mean(:,:,:,flipx3,i,j));
        end
    end
    ui_mean(:,3) = 0;
end

%% enforce reflection symmetry in x1=0
if b_apply_reflection_symmetry_x1
    fprintf('enforcing reflection symmetry in x1=0\n');
    for i = 1 : 3
        for j = 1 : 3
            sgn = (1 - 2*(i==1)) * (1 - 2*(j==1));
            Rij_mean(:,:,:,:,i,j) = ...
                1/2*(Rij_mean(:,:,:,:,i,j) + sgn*Rij_mean(flipx1p,flipx1,:,:,i,j));
        end
    end
    ui_mean = 1/2*(ui_mean(flipx1p,:) + ui_mean);
    %ui_var  = 1/2*(ui_var(flipx1p,:) + ui_var);
end

%% interpolate to regular grid
fprintf('interpolating in x1 direction...\n');
n_interp    = 65;
xwall       = -H/2;
x1vec       = linspace(-H/2, 0, n_interp);
x1prime     = linspace(-H/2, 0, n_interp);
x1padded    = [H/2; euler.x1vec; -H/2];
H_truncated = H/2;
% interpolate over x1',x1 direction
basis       = zeros(n_interp, euler.n_x1);
for i = 1 : euler.n_x1
    delta   = zeros(euler.n_x1,1);
    delta(i)= 1;
    basis(:,i) = interp1(x1padded, [0;delta;0], x1vec, 'spline', 'extrap');
end
Rij_mean    = pagemtimes(basis, pagemtimes(Rij_mean, basis'));
ui_mean     = basis*ui_mean;%interp1(x1padded, [0 0 0; ui_mean; 0 0 0], x1vec, 'spline', 'extrap');

%% define grid size
n_grid      = size(Rij_mean,2:4);

%% check positive definite
fprintf('checking eigenvalues...\n');
Rij_cospectrum= fft(fft(ifftshift(ifftshift(Rij_mean,4),3),[],3),[],4);
Rij_cospectrum= permute(Rij_cospectrum, [1 5 2 6 3 4]);
Rij_cospectrum= reshape(Rij_cospectrum, 3*n_grid(1), 3*n_grid(1), n_grid(2), n_grid(3));
Rij_mineig   = zeros(n_grid(2),n_grid(3));
Rij_transperr= zeros(n_grid(2),n_grid(3));
for k2idx = 1 : n_grid(2)
    for k3idx = 1 : n_grid(3)
        R       = Rij_cospectrum(:,:,k2idx,k3idx);
        Rij_transperr(k2idx,k3idx) = norm(R-R','fro');
        R       = 1/2*(R+R');
        lambda  = eig(R);
        Rij_mineig(k2idx,k3idx) = min(lambda);
    end
end
fprintf('max error in symmetry: %g\n', max(Rij_transperr(:)));
fprintf('minimum eigenvalue: %g\n', min(Rij_mineig(:)));

%% obtain variance
ui_var      = zeros(length(x1vec), 3);
for m = 1 : length(x1vec)
    ui_var(m,1) = Rij_mean(m,m,x2vec==0,x3vec==0,1,1);
    ui_var(m,2) = Rij_mean(m,m,x2vec==0,x3vec==0,2,2);
    ui_var(m,3) = Rij_mean(m,m,x2vec==0,x3vec==0,3,3);
end

%% report 
fprintf('domain size:  %0.3f x %0.3f x %0.3f\n', H, L, W);
fprintf('truncated to: %0.3f x %0.3f x %0.3f\n', H_truncated, L_truncated, W_truncated);
fprintf('              %d x %d x %d x %d grid points\n', ...
    length(x1prime), length(x1vec), length(x2vec), length(x3vec));

%% add data to two-point correlation
correlation     = ChannelFlowCorrelation(x1vec, x2vec, x3vec, xwall, 0);
tic;
correlation.assign(Rij_mean, ui_mean.',1,1);
toc;

%% save to file
lagrangian_file = sprintf(lagrangian_pat, src_dir);
fprintf('saving to %s\n', lagrangian_file);
save(lagrangian_file, 'correlation', '-v7.3');
%warning('disabled save')
fprintf('done\n');

%% evaluate two point correlation
ix1p            = 65;
[x1p,x1m,x2m,x3m]=ndgrid(correlation.x1prime(ix1p), ...
                         correlation.x1vec, ...
                         correlation.x2vec,...
                         correlation.x3vec);
n_points        = numel(x1p);
n_elements      = prod(correlation.n_x);
fprintf('selecting %d points from %d x %d x %d x %d = %d element grid\n', ...
    n_points, correlation.n_x, n_elements);

xp              = [correlation.x1prime(ix1p); 0; 0];
xq              = [x1m(:) x2m(:) x3m(:)].';
%xq              = [correlation.x1prime(ix1p); 0; 0];
%xp              = [x1m(:) x2m(:) x3m(:)].';

tic;
Rij_interp      = correlation.covarianceTensor(xp, xq);
toc;
Rij_interp      = reshape(Rij_interp, [3 3 correlation.n_x([2 3 4])]);
Rij_interp      = permute(Rij_interp, [3 4 5 1 2]);

Rij_ref         = squeeze(Rij_mean(ix1p, :, :, :, :, :));

fprintf('difference in Rij:\n');
disp(norm(Rij_ref(:) - Rij_interp(:)));

%% evaluate mean
[~,ui_interp]   = correlation.reynolds([1;0;0]*correlation.x1prime, [0;0;0]*correlation.x1prime);
fprintf('difference in Ui:\n');
disp(norm(ui_interp - ui_mean', 'fro'));

uiuj_ref        = correlation.reynoldsStress([1;0;0]*correlation.x1prime);


%% display interpolated covariance
figure(1);
clf;
c1=2;
c2=2;
ix3 = find(x3vec == 0);
Ruv = squeeze(Rij_interp(:,:,:,c1,c2)) ./ sqrt(ui_var(:,c2) * ui_var(ix1p,c1));
imagesc(correlation.x2vec, correlation.x1vec, Ruv(:,:,ix3));
axis equal tight xy;
colorbar;

xlabel('$x/h$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
caxis([-1 1]);
colormap(redblue);
cb=colorbar;
title(cb,'$R_{uu}$', 'interpreter', 'latex', 'fontsize', font_size);

%% 3D view of covariance
figure(2);
clf;
plot3(0, correlation.x1prime(ix1p), 0, 'co', 'MarkerSize', 6, 'MarkerFaceColor', 'c');
hold on;

clevel = setdiff(-1 : 0.1 : 1, 0);
h_p = [];
n_levels = length(clevel);
cmap = redblue(n_levels);

for n = 1 : n_levels
    hs = isosurface(correlation.x2vec, correlation.x1vec, correlation.x3vec, Ruv, clevel(n));
    p  = patch(hs);
    p.FaceColor = cmap(n,:);
    p.EdgeColor = 'none';
    p.FaceAlpha = 0.2;
    h_p(n) = p;
    hold on;
end

ix2slice = 1 : 8 : length(correlation.x2vec);
h_slice = slice(correlation.x2vec, correlation.x1vec, correlation.x3vec, Ruv, correlation.x2vec(ix2slice), [], []);
set(h_slice, 'edgecolor', 'none');
h_contour=contourslice(correlation.x2vec, correlation.x1vec, correlation.x3vec, ...
    Ruv, correlation.x2vec(ix2slice), [], [], ...
    clevel);
set(h_contour, 'facecolor', 'none', 'edgecolor', 'k', 'linewidth', 1);

axis equal tight xy;
caxis([-1 1]);
colormap(redblue);
cb=colorbar;
ylim([-1 0]*H/2);
xlim([-1 1]*L_truncated);
zlim([-1 1]*W_truncated);
box on;
xlabel('$x/h$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
zlabel('$z/h$', 'interpreter', 'latex', 'fontsize', font_size);
title(cb,'$R_{uu}$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
view(30,+45);
camup([0 1 0]);

%% two-point correlation
figure(3);
clf;
Ruv = squeeze(euler.Rij_mean(ix1p,:,:,ix3,c1,c2)) ./ sqrt(euler.ui_var(:,c1) * euler.ui_var(ix1p,c2));
imagesc(euler.x2vec, euler.x1vec, Ruv );
axis equal tight xy;
colormap(redblue);
caxis([-1 1]);
disp([min(Ruv,[],'all') max(Ruv,[],'all')]);

%% mean flow
figure(10);
clf;
cmap=brewermap(3,'Dark2');
for c = 1 : 3
    plot(x1prime, ui_mean(:,c), '-', 'color', cmap(c,:), 'LineWidth', 2, 'DisplayName', 'Reference');
    hold on;
    plot(correlation.x1prime, ui_interp(c,:), 'o', 'color', cmap(c,:), 'DisplayName', 'Interpolated');
end

xlabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$U_2(y)$', 'interpreter', 'latex', 'fontsize', font_size);
ylim([0 1.2]);
xlim([-1 1]);
set(gca,'ticklabelinterpreter','latex','fontsize',font_size);

%% plot Reynolds stres
figure(11);
clf;
% normal reynolds stresses
hold on;
plot(x1prime,  uiuj_ref(:,1,1), 'bo-', 'DisplayName', '$vv$')
plot(x1prime,  uiuj_ref(:,2,2), 'ro-', 'DisplayName', '$uu$')
plot(x1prime,  uiuj_ref(:,3,3), 'go-', 'DisplayName', '$ww$')
% reynolds shear stress
plot(x1prime,  uiuj_ref(:,2,1), 'ko-', 'DisplayName', '$uv$')

% spanwise stresses - should be zero
plot(x1prime, uiuj_ref(:,2,3), 'cx-', 'DisplayName', '$uw$');
plot(x1prime, uiuj_ref(:,3,1), 'mx-', 'DisplayName', '$vw$');

pbaspect([4/3 1 1]);
xlabel('$y/h$', 'interpreter', 'latex', 'fontsize', 20);
ylabel('$\langle u_i u_j\rangle$', 'interpreter', 'latex', 'fontsize', 20);
set(gca,'ticklabelinterpreter','latex','fontsize',20);;
set(legend,'interpreter','latex','fontsize',20);


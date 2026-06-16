%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% hit_to_homogeneous.m
% convert a HIT isotropic GP to a homogeneous GP model
%
addpath([pwd '/../../']);
makepath;

%% input parameters
src_dir             = 'L:\DAChallenge\DA_CASE01_12092025\DA_CASE01_TR\';
mean_model_pat      = '%s/../MeanFlow.mat';
hit_model_pat       = '%s/models/IsotropicGP.mat';
hom_model_pat       = '%s/DA_CASE01_TR_ppp_0_050/CV10-SP/epoch0/MirrorGP128.mat';
font_size           = 24;
truncate            = false; % flag to enable or disable trunctation of high wavenumber modes
n_grid_x            = 128;

%% start parallel pool
pool                = gcp('nocreate');
if isempty(pool)
    pool            = parpool('Threads');
end


%% load mean flow model
mean_file           = sprintf(mean_model_pat, src_dir);
fprintf('loading mean flow from %s\n', mean_file);
fs                  = load(mean_file);
duct                = fs.duct;
flow                = fs.flow;

%% load HIT isotropic GP model
hit_model_file     = sprintf(hit_model_pat, src_dir);
hom_model_file     = sprintf(hom_model_pat, src_dir);
fprintf('loading %s\n', hit_model_file);
fs                  = load(hit_model_file);
hit                 = fs.gpmodel;
u_var               = mean(hit.variance([0;0;0]));
u_prime             = sqrt(u_var);

fprintf('done\n');

%% create homogeneous GP model
n_grid              = [1 2 2] * n_grid_x;
dx                  = [2 4 4] * flow.h ./ n_grid;
domainSize          = n_grid .* dx;
% create uniform grid 
x1pad               = (0 : (n_grid(1)-1)) / n_grid(1) * domainSize(1);
x2pad               = (0 : (n_grid(2)-1)) / n_grid(2) * domainSize(2);
x3pad               = (0 : (n_grid(3)-1)) / n_grid(3) * domainSize(3);
fprintf('creating HomogeneousGP model on %dx%dx%d grid\n', n_grid(1), n_grid(2), n_grid(3));
hom                 = HomogeneousGP(x1pad, x2pad, x3pad);

%% override mean flow field
% map mean flow coordinate to periodic domain [0,2h] x [0,2h] x [0,2h]
x1map               = hom.x1vec;
x2map               = mod(hom.x2vec, 2*flow.h);
x3map               = mod(hom.x3vec, 2*flow.h);
% map to nearest wall-normal coordinate
x2map               = min(x2map, 2*flow.h - x2map);
x3map               = min(x3map, 2*flow.h - x3map);
% compute mean flow at new grid points
[x1m,x2m,x3m]       = ndgrid(x1map, x2map, x3map);
xquery              = [x1m(:) x2m(:) x3m(:)]';
U_mean              = reshape(duct.meanFlow(xquery)', [size(x1m) 3]); % n1, n2, n3, 3
% apply antisymmetry condition to mean flow
flip2               = 1 - 2*(hom.x2vec > 2*flow.h);
flip3               = 1 - 2*(hom.x3vec > 2*flow.h);
U_mean              = U_mean .* reshape(flip2, [1 hom.n_x(2) 1]) .* reshape(flip3, [1 1 hom.n_x(3)]);
% update mean flow field in HIT object
hit.x1vec           = hom.x1vec;
hit.x2vec           = hom.x2vec;
hit.x3vec           = hom.x3vec;
hit.U_mean          = U_mean;
hit.domainSize      = domainSize;
hit.domain          = [0 0 0; domainSize];
hit.n_x             = [length(hit.x1vec) length(hit.x2vec) length(hit.x3vec)];

%% initialise with spectrum and mean flow from HIT
hom.fromIsotropicGP(hit, 'Truncate', truncate);

% spectral density of even modes should be zero in y and z directions
hom.kernelFactor(:,:,:,1:2:end,:) = 0;
hom.kernelFactor(:,:,:,:,1:2:end) = 0;
% re-scale kernel to give same variance
hom.updateVariance();
hom_var = hom.variance([0;0;0]);
hit_var = hit.variance([0;0;0]);
scale   = sqrt(sum(hit_var) / sum(hom_var));
hom.kernelFactor = hom.kernelFactor * scale;
% update variance
hom.updateVariance();

fprintf('done\n');

%% apply incompressibility to mean flow
fprintf('applying incompressibility to mean flow\n');
[k1m,k2m,k3m]   = ndgrid(hom.k1vec, hom.k2vec, hom.k3vec); % obj.n_x(1), obj.n_x(2), obj.n_x(3)
kmat            = cat(4, k1m, k2m, k3m); % obj.n_x(1), obj.n_x(2), obj.n_x(3), 3
clear k1m k2m k3m;
kmat            = permute(kmat, [4 5 1 2 3]); % 3, 1, obj.n_x(1), obj.n_x(2), obj.n_x(3)
kikj            = kmat .* permute(kmat, [2 1 3 4 5]);% 3, 3, obj.n_x
k2              = sum(kmat.^2, 1); % 1,1,obj.n_x(1), obj.n_x(2), obj.n_x(3)
kikj            = kikj ./ k2;
kikj(:,:,1,1,1) = 0;
hom.meanWeights = hom.meanWeights - pagemtimes(kikj, hom.meanWeights); % project out component of mean flow parallel to k
clear khat kmat k2 w_dot_k;

%% check mean flow
% sample a set of grid points in the measurement domain
[x1m,x2m,x3m]       = ndgrid(hom.x1vec, hom.x2vec, hom.x3vec);
query               = [x1m(:) x2m(:) x3m(:)]';
U_hom               = hom.meanFlow(query);
U_hit               = hit.meanFlow(query);
U_error_rms         = rms(U_hit - U_hom, 2);

fprintf('RMS discrepancy in mean flow: %g %g %g\n', U_error_rms);
fprintf('RMS of mean flow from hit:    %g %g %g\n', rms(U_hit,2));

U_hom               = permute(reshape(U_hom, [3 size(x1m)]), [2 3 4 1]);
U_hit               = permute(reshape(U_hit, [3 size(x1m)]), [2 3 4 1]);
U_error             = U_hom - U_hit;

%% compute vgt 
fprintf('computing vgt of mean flow...\n');
vgt                 = hom.vgt(hom.meanWeights, query);
vgt                 = reshape(vgt,[3 3 n_grid]);
vgt                 = permute(vgt, [3 4 5 1 2]);
omega = cat(4, ...
    vgt(:,:,:,3,2)-vgt(:,:,:,2,3), ...
    vgt(:,:,:,1,3)-vgt(:,:,:,3,1), ...
    vgt(:,:,:,2,1)-vgt(:,:,:,1,2));
enstrophy = sum(omega.^2,4);

%% plot mean flow field
figure(1);
clf;
pcolor(hom.x2vec/flow.h, hom.x3vec/flow.h, ...
    squeeze(U_hom(1,:,:,1))' / flow.U_bulk, ...
    'EdgeColor','none');
clim([-1.2 1.2]);
axis equal tight;
xlabel('$y/h$', 'Interpreter', 'Latex', 'FontSize', font_size);
ylabel('$z/h$', 'Interpreter', 'Latex', 'FontSize', font_size);
cb=colorbar;
title(cb,'$U/U_{b}$','Interpreter','latex','FontSize',font_size);
set([cb gca], 'TickLabelInterpreter', 'latex', 'FontSize', font_size);
xlim([0 4]);
ylim([0 4]);
set(gca,'xtick',0:4,'ytick',0:4);

exportgraphics(gcf, 'figures/case1_mean_flow_antisymmetry.png', 'ContentType', 'Image');

%% compare two-point correlation
rvec                = [0;1;0]*hom.x2vec;
R_hom               = hom.covarianceTensor(rvec, [0;0;0]); % 3,n1,3,1
R_hom               = permute(R_hom, [2 1 3 4]); % n1,3,3
R_hit               = hit.covarianceTensor(rvec, [0;0;0]); % 3,1,3,n1
R_hit               = permute(R_hit, [2 1 3 4]); % n1,3,3

%% save homogeneous GP model
fprintf('saving %s\n', hom_model_file);
fs.gpmodel          = hom;
save(hom_model_file, '-struct', 'fs', '-v7.3');
%warning('Save disabled for now');
fprintf('done\n');

%% report Reynolds stress tensor
Rij                 = hom.R00;
fprintf('Rij/u''^2 = \n');
disp(Rij/u_var);

%% plot comparison of mean flow field
figure(11);
clf;
scale   = 1;
bg      = vecnorm(U_error,2,4);
ix1     = 1;

ry = 1 : 4 : hom.n_x(2);
rz = 1 : 4 : hom.n_x(3);
pcolor(squeeze(x2m(ix1,ry,rz)), squeeze(x3m(ix1,ry,rz)), ...
       squeeze(bg(ix1,ry,rz)), 'EdgeColor', 'none');

hold on;
quiversc(x2m(ix1,ry,rz), x3m(ix1,ry,rz), U_hit(ix1,ry,rz,2), U_hit(ix1,ry,rz,3), scale, 'k');
quiversc(x2m(ix1,ry,rz), x3m(ix1,ry,rz), U_hom(ix1,ry,rz,2), U_hom(ix1,ry,rz,3), scale, 'r');
cb=colorbar;
title('Velocity Disrepancy [m/s]')
axis equal tight xy;
xlim(hit.domain(:,2));
ylim(hit.domain(:,3));
xlabel('$x$','interpreter','latex');
ylabel('$y$','interpreter','latex');
set(gca,'ticklabelinterpreter','latex','fontsize',20);



%% plot comparison of models
figure(10);
clf;
layout = tiledlayout(2,3,'TileSpacing','Compact','Padding','Compact');

for i = 1 : 3
    for j = i : 3
        if i == j
            nexttile(i, [1 1]);
        else
            nexttile(3+i, [1 1]);
            disp([i j])
        end
        plot(rvec(2,:)/flow.h, R_hom(:,i,j)/u_var, 'o-', 'DisplayName', 'Hom');
        hold on;
        plot(rvec(2,:)/flow.h, R_hit(:,i,j)/u_var, 'x-', 'DisplayName', 'HIT');
    
        plot([1 1]*domainSize(1)/flow.h, [-1 1], 'k--', 'HandleVisibility','off')
    
        pbaspect([4/3 1 1]);
        box on;
        xlabel('$r$','Interpreter','latex','FontSize',font_size);
        ylabel(sprintf('$R_{%d%d}(r)/{u''}^2$',i,j),'Interpreter','latex','FontSize',font_size);
        set(gca,'FontSize',font_size,'TickLabelInterpreter','latex');
        ylim([-1 1]);
        set(gca,'xtick',0:4);
    end
end

exportgraphics(gcf, 'figures/case1_correlation_antisymmetry.png', 'ContentType', 'Image');

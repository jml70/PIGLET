%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
% train Gaussian process model of turbulent channel flow
% based on previous reconstructions using Gaussian process regression

addpath([pwd '/../shenfun']);
addpath([pwd '/../misc']);
makepath;

%% input parameters
% where to find the training data
if isunix
    src_dir     = '/scratch/jml1g18/tcf/Re180/';
else
    src_dir     = 'L:\shenfun\Re180\';
end
dset            = 'downsample2x/noise1/360u';
if ~isempty(getenv('DATASET'))
    dset        = getenv('DATASET');
end

% training dataset
input_pat       = '%s/%s/epoch%d/GPModel.mat';
input_file_fun  = @(epoch) sprintf(input_pat, src_dir, dset, epoch);

% range of data to process
epoch           = 5;           % index of epoch, or -1 to use latest

% fitting parameters
n_max_iter      = 1000;     % number of iterations to enforce positive definite condition (0 to disable)
pgtol           = 1e-8;     % tolerance on objective function gradient
b_save          = true;     % save to file after?

% debug plot options
font_size       = 20;
fig_offset      = 0;
x1plot          = -.92;

%% get cluster options from environment variables
slurm_task_id   = getenv('SLURM_ARRAY_TASK_ID');
if ~isempty(slurm_task_id)
    slurm_task_id= str2double(slurm_task_id);
end
if ~isempty(getenv('EPOCH'))
    epoch       = str2double(getenv('EPOCH'));
end

%% start parallel pool
pool            = gcp('nocreate');
if isempty(pool)
    pool        = parpool('Threads');
end

%% load correlation object from current epoch
if epoch < 0
    fprintf('Searching for latest epoch...\n');
    epoch       = find_last_file(input_file_fun, 0);
    fprintf('latest model found at epoch %d\n', epoch);
end

if ~b_save
    warning('Save disabled. Result will not be saved.');
end

%% find range of input data from previous epoch
correl_file     = input_file_fun(epoch);
fprintf('Loading correlation object from previous epoch\n');
fprintf('   epoch%d: %s\n', epoch, correl_file);
fs              = load(correl_file);
tstep           = fs.tstep;
subdomain_range = fs.subdomain_range;
correlation     = fs.correlation;

%% report
fprintf('Updated model contains data from:\n');
disp(fs.subdomain_range);
disp(fs.tstep); 

%% fit two point velocity correlation 
% create Reynolds-Tiederman eddy viscosity model
% Equation (2.1) of Madhusudanan 2019
kappa       = 0.40;%0.426;
A           = 31;%25.4;%25.4; % constants come from del Alamo and Jimenez 2006
Re_tau      = 220;
h           = 1.0;% channel half height
nuT_fun     = @(z) CessEddyViscosity(z, h, Re_tau, A, kappa);

%
Rij_grid    = correlation.projectResolvent(201, n_max_iter, nuT_fun, pgtol);

%% save to file
%{
% create model corresponding to the next epoch
correl_out      = output_file_fun(fs.correlation.modelEpoch);
correl_dir      = fileparts(correl_out);
if exist(correl_dir,'dir') == 0
    mkdir(correl_dir);
end
fs.input_pat        = input_pat;
fs.subdomain_range  = subdomain_range;
fs.tstep            = tstep;
% training options
fs.training                 = struct();
fs.training.n_max_iter      =n_max_iter;
fs.training.subdomain_range =subdomain_range;
fs.training.tstep_range     = tstep;
fs.training.b_used          = b_used_for_training;
% details of model and its numerical solution
fs.training.n_max_iter      = n_max_iter;
fs.training.pgtol           = pgtol;
fs.training.b_solenoidal    = b_solenoidal;
fs.training.b_symmetry      = b_symmetry;
fs.training.b_noslip        = b_noslip;
fs.training.b_rho_square    = b_rho_square;
fs.training.b_regularise    = b_regularise;
fprintf('saving to %s\n', correl_out);
if b_save
    save(correl_out, '-struct', 'fs', '-v7.3');
else
    warning('Save disabled. Result was not saved.');
end
fprintf('done\n');
%}

%% do not plot figures on cluster
if isunix
    return;
end

%% get velocity variance
% estimate from single point statistics
uiuj_ref        = correlation.reynoldsStress([1;0;0]*correlation.x1vec);
% estimate from two point statistics
uiuj_mean       = zeros(correlation.n_x(1), 3, 3);
ir2_origin      = knnsearch(correlation.r2vec(:), 0, 'K', 1);
ir3_origin      = knnsearch(correlation.r3vec(:), 0, 'K', 1);

for ix1 = 1 : correlation.n_x(1)
    uiuj_mean(ix1,:,:) = squeeze(Rij_grid(ix1, ix1, ir2_origin, ir3_origin, :, :));
end

%% plot Reynolds stres
figure(fig_offset+3);
clf;
% normal reynolds stresses
x1vec=correlation.x1vec;
u_tau=fs.flow.u_tau;
plot(x1vec, uiuj_mean(:,1,1)/u_tau^2, 'bx-', 'DisplayName', '$vv$');
hold on;
plot(x1vec,  uiuj_ref(:,1,1)/u_tau^2, 'bo-', 'HandleVisibility', 'off')

plot(x1vec, uiuj_mean(:,2,2)/u_tau^2, 'rx-', 'DisplayName', '$uu$');
plot(x1vec,  uiuj_ref(:,2,2)/u_tau^2, 'ro-', 'HandleVisibility', 'off')

plot(x1vec, uiuj_mean(:,3,3)/u_tau^2, 'gx-', 'DisplayName', '$ww$');
plot(x1vec,  uiuj_ref(:,3,3)/u_tau^2, 'go-', 'HandleVisibility', 'off')

% reynolds shear stress
plot(x1vec, uiuj_mean(:,2,1)/u_tau^2, 'kx-', 'DisplayName', '$uv$');
plot(x1vec,  uiuj_ref(:,2,1)/u_tau^2, 'ko-', 'HandleVisibility', 'off')

%plot(x1vec, uiuj_mean(:,1,2)/u_tau^2, 'ko-', 'DisplayName', '$vu$');

% spanwise stresses - should be zero
plot(x1vec, uiuj_mean(:,2,3)/u_tau^2, 'cx-', 'DisplayName', '$uw$');
plot(x1vec, uiuj_mean(:,3,2)/u_tau^2, 'mx-', 'DisplayName', '$wu$');
ylim([-1 8]);

pbaspect([4/3 1 1]);
xlabel('$y/h$', 'interpreter', 'latex', 'fontsize', 20);
ylabel('$\langle u_i u_j\rangle^+$', 'interpreter', 'latex', 'fontsize', 20);
set(gca,'ticklabelinterpreter','latex','fontsize',20);
set(legend,'interpreter','latex','fontsize',20);
set(gcf,'FileName','RST_profile.fig');

%% plot two point correlation at x2=x3=0
figure(fig_offset+4);
clf;
layout=tiledlayout(2,3,'TileSpacing','compact','Padding','compact');
for i = 1 : 3
    for j = i : 3
        nexttile;
        S=pcolor(x1vec, x1vec, Rij_grid(:,:,ir2_origin,ir3_origin,i,j) / u_tau^2);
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
figure(fig_offset+5);
clf;
ix1             = knnsearch(x1vec(:), x1plot);
ix1p            = ix1;
i               = 2;
j               = 2;
clevel          = setdiff(-1 : 0.1 : 1, 0)*10;

Rij             = squeeze(Rij_grid(ix1p, ix1,:,:,i,j));
Rij             = Rij / u_tau^2;

S = pcolor(correlation.r2vec, correlation.r3vec, Rij');
hold on;
contour(correlation.r2vec, correlation.r3vec, Rij', clevel, 'k', 'linewidth', 1);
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
figure(fig_offset+6);
clf;
Rij         = squeeze(Rij_grid(ix1p,:,:,ir3_origin,i,j)) / u_tau^2;

S_plot      = pcolor(correlation.r2vec, correlation.x1vec, Rij);
hold on;
[C,h_contour]=contour(correlation.r2vec, correlation.x1vec, Rij, clevel);
[~,h0]      = contour(correlation.r2vec, correlation.x1vec, Rij, [0 0]);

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


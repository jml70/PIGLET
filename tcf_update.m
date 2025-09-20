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
dset            = 'downsample32x/noise1/72mean';
if ~isempty(getenv('DATASET'))
    dset        = getenv('DATASET');
end

% training dataset
input_pat       = '%s/%s/epoch%d/GPModel-t%06d-s%04d.mat';
input_file_fun  = @(epoch,t,s) sprintf(input_pat, src_dir, dset, epoch, t, s);
output_pat      = '%s/%s/epoch%d/GPModel.mat';
output_file_fun = @(epoch) sprintf(output_pat, src_dir, dset, epoch);

% range of data to process
epoch           = -1;           % index of epoch, or -1 to use latest

% fitting parameters
b_update_mean   = true;     % iteratively update estimate of mean flow?
b_noslip        = true;     % enforce no slip boundary condition?
b_solenoidal    = true;     % enforce mass continuity?
b_symmetry      = true;     % enforce symmetry?
b_regularise    = false;    % use energy regularisation to keep energy consistent with one point estimator
n_max_iter      = 1000;     % number of iterations to enforce positive definite condition (0 to disable)
pgtol           = 1e-8;     % tolerance on objective function gradient
b_save          = true;     % save to file after?
b_rho_square    = false;    % use squared weight term?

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
    epoch       = find_last_file(output_file_fun, 0);
    fprintf('latest model found at epoch %d\n', epoch);
end

if ~b_save
    warning('Save disabled. Result will not be saved.');
end

%% find range of input data from previous epoch
correl_old       = output_file_fun(epoch);
fprintf('Loading correlation object from previous epoch\n');
fprintf('   epoch%d: %s\n', epoch, correl_old);
fs              = load(correl_old, 'subdomain_range', 'tstep');
tstep           = fs.tstep;
subdomain_range = fs.subdomain_range;

fprintf('training model on timsteps:\n');
disp(tstep);
fprintf('samples within each timstep:\n');
disp(subdomain_range);

%% check for existence of training data
[smat,tmat]     = ndgrid(subdomain_range, tstep);
b_used_for_training= false(numel(tmat),1);
s0vec           = [];
t0vec           = [];
for n = 1 : numel(tmat)
    % index of first sample subdomain/timstep
    s0          = smat(n);
    t0          = tmat(n);
    input_file  = input_file_fun(epoch, t0, s0);
    if exist(input_file, 'file') ~= 0
        % store for later
        s0vec   = [s0vec; s0];
        t0vec   = [t0vec; t0];
        % add training samples to list of samples used
        fs      = load(input_file, 'subdomain_range', 'tstep');
        [s,t]   = ndgrid(fs.subdomain_range, fs.tstep);
        b_used_for_training = b_used_for_training | ismember([smat(:) tmat(:)], [s(:) t(:)], 'rows');
    end
end
b_used_for_training   = reshape(b_used_for_training, size(tmat));
n_samples_used  = nnz(b_used_for_training);
n_samples_expected=numel(tmat);
n_train         = length(s0vec);
fprintf('found training data in %d files\n', n_train);
fprintf('corresponding to %d samples (expected %d)\n', n_samples_used, n_samples_expected);
if n_train < 1
    error('no training data found');
end
if n_samples_used < n_samples_expected
    warning('found fewer training data than expected');
end

%% accumulate training data from files
input_file      = input_file_fun(epoch, t0vec(1), s0vec(1));
fprintf('loading training data:\n');
fprintf('   %s\n', input_file);
fs              = load(input_file);
correlation     = fs.correlation;

for n = 2 : n_train
    %% load
    input_file      = input_file_fun(epoch, t0vec(n), s0vec(n));
    fprintf('   %s\n', input_file);
    fs_new          = load(input_file);
    %% accumulate
    fs.correlation.accumulate(fs_new.correlation);
    fs.subdomain_range= union(fs.subdomain_range, fs_new.subdomain_range);
    fs.tstep        = union(fs.tstep, fs_new.tstep);
end

% check
fprintf('Combined model has data from %d samples\n', fs.correlation.n_train_hyper);
if fs.correlation.n_train_hyper ~= n_samples_used
    warning('expected %d samples', n_samples_used);
end

%% report
fprintf('Updated model contains data from:\n');
disp(fs.subdomain_range);
disp(fs.tstep); 

%% fit two point velocity correlation
Rij_grid        = correlation.fit('Solenoidal', b_solenoidal, ...
    'NoSlip', b_noslip, ...
    'MaxIter', n_max_iter, ...
    'PGTol', pgtol, ...
    'Regularise', b_regularise, ...
    'RhoSquare', b_rho_square, ...
    'UpdateMean', b_update_mean);

%{
correlation.Rij_train_four=conj(correlation.Rij_train_four);
Rij_grid        = correlation.updateHyper(...
    'Solenoidal',b_solenoidal, ...
    'NoSlip',b_noslip,...
    'Symmetry',b_symmetry);
%}

%% save to file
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

%% do not plot figures on cluster
if isunix
    return;
end

%% evaluate solution on Cartesian grid
% inverse transform
Rij_grid        = ifft(ifft(correlation.Rij_four,[],5),[],6,'symmetric');
% shift origin to r2vec==0, r3vec==0
Rij_grid        = fftshift(fftshift(Rij_grid,6),5);
% evaluate inner product with spline
B0x1_grid       = correlation.splinebasis(correlation.x1vec, 0); % zeroth derivative (interpolant) at grid points
Rij_grid        = tensorprod(full(B0x1_grid), Rij_grid, 2, 1);% size now n_spline,3,n_spline,3,n_k2,n_k3
Rij_grid        = tensorprod(Rij_grid, full(B0x1_grid), 3, 2);% size now n_spline,3,3,n_k2,n_k3,n_spline
% order as n_spline,n_spline,n_k2,n_k3,3,3
Rij_grid        = permute(Rij_grid, [1 6 4 5 2 3]);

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


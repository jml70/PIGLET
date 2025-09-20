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
dset            = 'downsample32x/noise1/360halfres';
if ~isempty(getenv('DATASET'))
    dset        = getenv('DATASET');
end

% reference dataset
% b_use_reference = true;        % use reference data to train model?
% correl_pat      = '%s/%s/noise1/360/reference/GPModel.mat';
% correl_file_fun = @(epoch) sprintf(correl_pat, src_dir, dset);
% input_pat       = '%s/%s/t%06d/s%04d-noise1.mat';
% input_file_fun  = @(epoch,t,s) sprintf(input_pat, src_dir, dset, t, s);
% u_noise_ref     = 1e-4;         % noise level to assume when using reference data

% training dataset
b_use_reference = false;        % use reference data to train model?
correl_pat      = '%s/%s/epoch%d/GPModel-t050000-s0001.mat';
correl_file_fun = @(epoch) sprintf(correl_pat, src_dir, dset, epoch);
input_pat       = '%s/%s/epoch%d/t%06d/s%04d.mat';
input_file_fun  = @(epoch,t,s) sprintf(input_pat, src_dir, dset, epoch, t, s);

% range of data to process
epoch           = -1;           % index of epoch, or -1 to use latest
b_update_training=false;         % update training data? almost always yes

% fitting parameters
b_noslip        = true;     % enforce no slip boundary condition?
b_solenoidal    = true;     % enforce mass continuity?
n_max_iter      = 750;      % number of iterations to enforce positive definite condition (0 to disable)
pgtol           = 1e-8;     % tolerance on objective function gradient
b_save          = true;     % save to file after?
b_rho_square    = false;     % use squared weight term?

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
    latest_data = find_last_file(@(epoch)input_file_fun(epoch,50e3,72), 0);
    latest_model= find_last_file(correl_file_fun, 0);
    epoch       = min(latest_data, latest_model);
    fprintf('latest data  found at epoch %d\n', latest_data);
    fprintf('latest model found at epoch %d\n', latest_model);
end
correl_in       = correl_file_fun(epoch);
fprintf('Epoch %d: loading correlation object %s\n', epoch, correl_in);
fs              = load(correl_in);
correlation     = fs.correlation;

if ~b_save
    warning('Save disabled. Result will not be saved.');
end

%% find range of data to process
tstep           = fs.tstep;
subdomain_range = fs.subdomain_range;
fprintf('training model on timsteps:\n');
disp(tstep);
fprintf('samples within each timstep:\n');
disp(subdomain_range);

%% update training data
if correlation.n_train_hyper < 1 && ~b_update_training
    error('There are no training data in the model and training was not requested');
end

if b_update_training
    %% check for existence of training data
    [smat,tmat]     = ndgrid(subdomain_range, tstep);
    n_train         = numel(tmat);
    fprintf('checking for %d files\n', n_train);
    missing         = false(size(tmat));
    for tidx = 1 : n_train
        missing(tidx)= exist(input_file_fun(epoch, tmat(tidx), smat(tidx)), 'file') == 0;
    end
    if any(missing(:))
        error('Training data are missing: %d/%d files were not found', nnz(missing), numel(missing));
    end

    %% reset to current epoch
    correlation.resetKernelTrainingData(epoch);

    %% load
    for tidx = 1 : n_train
        %% load reconstruction
        t_add   = tic;
        fprintf('loading reconstruction %d at t=%d ...\n', smat(tidx), tmat(tidx));
        input_file      = input_file_fun(epoch, tmat(tidx), smat(tidx));
        ds              = load(input_file);

        %% select data source
        if b_use_reference
            %% interpolate reference
            ui_recon    = zeros([correlation.n_x,3]);
            [x1g,x2g,x3g]=ndgrid(correlation.x1vec,correlation.x2vec,correlation.x3vec);
            for c = 1 : 3
                ui_recon(:,:,:,c) = interpn(ds.x1ref,ds.x2ref,ds.x3ref,ds.ui_ref(:,:,:,c),x1g,x2g,x3g,'spline',0);
            end
            ds.ui_recon = ui_recon;
            ds.x1vec    = correlation.x1vec;
            ds.x2vec    = correlation.x2vec;
            ds.x3vec    = correlation.x3vec;
            %% create "noise" observation on reference data
            ds.xp       = ds.xp(1);
            ds.up       = ds.up(1);
            ds.up_noise = cellfun(@(x)ones(size(x))*sqrt(u_noise_ref), ds.up, 'UniformOutput', false);
        end

        assert(isequal(ds.x1vec, correlation.x1vec), 'expected grid for training data to match gaussian process model')
        assert(isequal(ds.x2vec, correlation.x2vec), 'expected grid for training data to match gaussian process model')
        assert(isequal(ds.x3vec, correlation.x3vec), 'expected grid for training data to match gaussian process model')
    
        %% add to mean flow correlation
        fprintf('   adding training data to two point correlation...\n')
        correlation.addKernelTrainingData(ds.ui_recon, ds.xp, ds.up, ds.up_noise);
        fprintf('   took %0.3fs\n', toc(t_add));
    end
end

%% fit two point velocity correlation
Rij_grid        = correlation.fit('Solenoidal', b_solenoidal, ...
    'NoSlip', b_noslip, ...
    'MaxIter', n_max_iter, ...
    'PGTol', pgtol, ...
    'RhoSquare', b_rho_square);

%% save to file
% create model corresponding to the next epoch
correl_out      = correl_file_fun(correlation.modelEpoch);
correl_dir      = fileparts(correl_out);
if exist(correl_dir,'dir') == 0
    mkdir(correl_dir);
end
fprintf('saving to %s\n', correl_out);
% update details of input files
fs.src_dir      = src_dir;
fs.input_pat    = input_pat;
fs.subdomain_range=subdomain_range;
fs.tstep        = tstep;
fs.correlation  = correlation;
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
figure(3);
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
figure(4);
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
figure(5);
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
figure(6);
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


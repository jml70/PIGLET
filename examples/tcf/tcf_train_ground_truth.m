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
dset            = 'downsample2x/noise1/360';
if ~isempty(getenv('DATASET'))
    dset        = getenv('DATASET');
end

% training dataset
correl_pat      = '%s/%s/epoch%d/GPModel.mat';
correl_file_fun = @(epoch) sprintf(correl_pat, src_dir, dset, epoch);
input_pat       = '%s/%s/epoch%d/t%06d/s%04d.mat';
input_file_fun  = @(epoch,t,s) sprintf(input_pat, src_dir, dset, epoch, t, s);

% where to save data
output_pat      = '%s/%s/epoch%s/GPModel_GroundTruth.mat';
output_file_fun = @(epoch) sprintf(correl_pat, src_dir, dset, epoch);

% range of data to process
epoch           = 4;           % index of epoch, or -1 to use latest
b_update_training=true;         % update training data? almost always yes

% fitt              ing parameters
b_noslip        = true;     % enforce no slip boundary condition?
b_solenoidal    = true;     % enforce mass continuity?
n_max_iter      = 1000;% 750;      % number of iterations to enforce positive definite condition (0 to disable)
pgtol           = 1e-8;     % tolerance on objective function gradient
b_save          = false;     % save to file after?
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
n_x1            = correlation.n_x(1);
n_k2            = correlation.n_k2;
n_k3            = correlation.n_k3;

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
    correlation.resetGroundTruthData();

    %% load
    for tidx = 1 : n_train
        %% load reconstruction
        t_add   = tic;
        fprintf('loading reconstruction %d at t=%d ...\n', smat(tidx), tmat(tidx));
        input_file      = input_file_fun(epoch, tmat(tidx), smat(tidx));
        ds              = load(input_file);
        assert(isequal(ds.x1vec, correlation.x1vec), 'expected grid for training data to match gaussian process model');
        assert(isequal(ds.x2vec, correlation.x2vec), 'expected grid for training data to match gaussian process model');
        assert(isequal(ds.x3vec, correlation.x3vec), 'expected grid for training data to match gaussian process model');

        %% interpolate reference
        ui_ref      = zeros([correlation.n_x,3]);
        [x1g,x2g,x3g]=ndgrid(correlation.x1vec,correlation.x2vec,correlation.x3vec);
        for c = 1 : 3
            ui_ref(:,:,:,c) = interpn(ds.x1ref,ds.x2ref,ds.x3ref,ds.ui_ref(:,:,:,c),x1g,x2g,x3g,'spline',0);
        end
    
        %% add to mean flow correlation
        fprintf('   adding training data to two point correlation...\n')
        correlation.addKernelTrainingData(ui_ref, ds.xp, ds.up, {ones(size(ds.up{1}))*1e-6});
        correlation.addGroundTruthData(ds.ui_recon, ui_ref);
        fprintf('   took %0.3fs\n', toc(t_add));
    end
end

%% fit two point velocity correlation to ground truth
R_phys      = correlation.fit(...
    'Solenoidal', b_solenoidal, ...
    'NoSlip', b_noslip, ...
    'MaxIter', n_max_iter, ...
    'PGTol', pgtol, ...
    'RhoSquare', b_rho_square);
R_phys      = permute(R_phys, [1 5 2 6 3 4]);

R_four      = fft(fft(ifftshift(ifftshift(R_phys,5),6),[],6),[],5);
R_four      = reshape(R_four, [3*n_x1 3*n_x1 n_k2 n_k3]);

%% fit transfer function model
[C_phys, G_four] = correlation.fitTransferFunction( ...
    'MaxIter', n_max_iter, ...
    'PGTol', pgtol);
C_four      = fft(fft(ifftshift(ifftshift(C_phys,5),6),[],6),[],5);
C_four      = reshape(C_four, [3*n_x1 3*n_x1 n_k2 n_k3]);

%% compare 2-norm
C_norm      = squeeze(pagenorm(C_four,2));
R_norm      = squeeze(pagenorm(R_four,2));
G_norm      = squeeze(pagenorm(G_four,2));

% maximum and minimum singular values
max_gain    = zeros(n_k2,n_k3);
min_gain    = zeros(n_k2,n_k3);
avg_gain    = zeros(n_k2,n_k3);
for ik2 = 1 : n_k2
    for ik3 = 1 : n_k3
        singular_values   = svd(G_four(:,:,ik2,ik3));
        max_gain(ik2,ik3) = max(singular_values);
        min_gain(ik2,ik3) = min(singular_values);
        avg_gain(ik2,ik3) = geomean(singular_values);
    end
end

k2vec       = correlation.k2vec;
k3vec       = correlation.k3vec;

%% plot
figure(10);
clf;
tiledlayout(1,4);

nexttile;
imagesc(fftshift(k2vec), fftshift(k3vec), fftshift(R_norm)')
colorbar;
axis equal tight xy;
title('$|R(k)|$','interpreter','latex','fontsize',20);

nexttile;
imagesc(fftshift(k2vec), fftshift(k3vec), fftshift(C_norm)')
colorbar;
axis equal tight xy;
title('$|C(k)|$','interpreter','latex','fontsize',20);

nexttile;
imagesc(fftshift(k2vec), fftshift(k3vec), fftshift(avg_gain)')
colorbar;
axis equal tight xy;
title('Avg Gain','interpreter','latex','fontsize',20);

nexttile;
imagesc(fftshift(k2vec), fftshift(k3vec), fftshift(min_gain)')
colorbar;
axis equal tight xy;
title('Min Gain','interpreter','latex','fontsize',20);

%% save to file
% create model corresponding to the next epoch
correl_out      = output_file_fun(correlation.modelEpoch);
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

%% compare autocorrelation and cross-correlation function at x2=x3=0
figure(1);
clf;

layout=tiledlayout(1,3);

j0              = find(correlation.r2vec == 0);
k0              = find(correlation.r3vec == 0);
R_x0            = reshape(R_phys(:,:,:,:,j0,k0), [3*n_x1 3*n_x1]);
C_x0            = reshape(C_phys(:,:,:,:,j0,k0), [3*n_x1 3*n_x1]);
G_x0            = G_four(:,:,j0,k0);% reshape(G_four(:,:,:,:,j0,k0), [3*n_x1 3*n_x1]);

nexttile;
imagesc(R_x0);
axis equal tight xy;
colorbar;
clim([-1 1]*.04);
title('Ground Truth');

nexttile;
imagesc(C_x0);
axis equal tight xy;
colorbar;
clim([-1 1]*.04);title('Ground Truth vs. Measurement')

nexttile;
imagesc(abs(G_x0));
axis equal tight xy;
colorbar;
%clim([-1 1]*1e3);
title('Transfer Function')
colormap redblue;

%% compare velocity variance and covariance
figure(2);
clf;
cmap = brewermap(6,'Dark2');
u_tau=fs.flow.u_tau;

for i = 1 : 3
    ui_var  = diag(squeeze(R_phys(:,i,:,i,j0,k0)));
    ui_covar= diag(squeeze(C_phys(:,i,:,i,j0,k0)));
    
    legstr  = sprintf('$\\langle u_%d u_%d \\rangle$', i, i);
    plot(correlation.x1vec, ui_var/u_tau^2, 'o-', 'Color', cmap(i,:), 'DisplayName', legstr);
    hold on;

    legstr  = sprintf('$\\langle u_%d v_%d \\rangle$', i, i);
    plot(correlation.x1vec, ui_covar/u_tau^2, 'x-', 'Color', cmap(i,:), 'DisplayName', legstr);
end

pbaspect([4/3 1 1]);
xlim([-1 0]);
ylim([0 8]);
set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
xlabel('$x_1/h$','interpreter','latex','fontsize',font_size);
ylabel('$\langle u_i v_j \rangle^+$','interpreter','latex','fontsize',font_size);
legend
set(legend,'interpreter','latex','fontsize',font_size);

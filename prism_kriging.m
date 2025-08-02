%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
% perform Kriging reconstruction of flow behind a square cylinder
addpath([pwd '/../misc']);
makepath;

%% input parameters
src_dir         = 'L:\ptvdata\SquarePrism\ds10_dt2\';
if isunix
    src_dir     = '/scratch/jml1g18/SquarePrism/';
end

input_pat       = '%s/t%05d.mat';
correl_pat      = '%s/%s/epoch%d/GPModel.mat';
update_pat      = '%s/%s/epoch%d/GPModel-t%05d.mat';
recon_pat       = '%s/%s/epoch%d/t%05d.mat';

epoch           = -1;                % training epoch
dset            = '120';

font_size       = 20;

training        = false;             % update training data?
uncertainty     = false;            % evaluate kriging uncertainty
sample_range    = 1;%1:120;            % range of datasets to process

%% load parameters from environment variables
if ~isempty(getenv('SLURM_ARRAY_TASK_ID'))
    slurm_task_id   = str2double(getenv('SLURM_ARRAY_TASK_ID'));
    slurm_chunk_size= 1;
    if ~isempty(getenv('SLURM_ARRAY_CHUNK_SIZE'))
        slurm_chunk_size= str2double(getenv('SLURM_ARRAY_CHUNK_SIZE'));
    end
    sample_range = sample_range(slurm_task_id : slurm_chunk_size : end);
end

if ~isempty(getenv('DATASET'))
    dset = getenv('DATASET');
end

if ~isempty(getenv('EPOCH'))
    epoch = str2num(getenv('EPOCH'));
end

%% start parallel pool
pool            = gcp('nocreate');
if isempty(pool)
    pool        = parpool('Threads');
end

%% load correlation from file
correl_file_fun = @(epoch) sprintf(correl_pat, src_dir, dset, epoch);
if epoch < 0
    fprintf('Searching for latest epoch...\n');
    [epoch,correl_in]=find_last_file(correl_file_fun, 0);
else
    correl_in   = correl_file_fun(epoch);
end

correl_file     = sprintf(correl_pat, src_dir, dset, epoch);
fs              = load(correl_file);
correlation     = fs.correlation;
x1vec           = fs.x1vec;
x2vec           = fs.x2vec;
x3vec           = fs.x3vec;

fprintf('updated model will be saved to:\n')
update_file     = sprintf(update_pat, src_dir, dset, epoch, sample_range(1));
fprintf('%s\n', update_file);
%warning('manual override of noise variance')
%correlation.noiseVariance=[1;1;2].*(0.04*150)^2;
%correlation.noiseVariance=[1;1;2].*(0.05*150)^2;

%% reset training data
correlation.resetKernelTrainingData(epoch);

%% iterate over samples
fprintf('reconstructing samples:\n');
disp(sample_range);

%% iterate over subdomains
for s = sample_range
    %% load input
    input_file      = sprintf(input_pat, src_dir, s);
    fprintf('sample=%3d\n', s);
    fprintf('   loading particle cloud: %s\n', input_file);
    ds              = load(input_file);
    ds.correl_file  = correl_file;% save which correlation object was used for Kriging
    ds.input_file   = input_file;
    n_p_train       = size(ds.xp{1}, 2);

    % cross-validation data
    n_cross         = size(ds.xp_ref{1}, 2);
    x_cross         = ds.xp_ref{1};
    u_cross_ref     = ds.up_ref{1};

    %% define grid for reconstruction
    ds.x1vec        = x1vec;
    ds.x2vec        = x2vec;
    ds.x3vec        = x3vec;
    [x1m,x2m,x3m]   = ndgrid(ds.x1vec, ds.x2vec, ds.x3vec);
    n_grid          = size(x1m);
    ximat           = [x1m(:) x2m(:) x3m(:)].';

    %% reconstruct
    fprintf('   kriging reconstruction:\n');
    t_interp        = tic;
    recon           = correlation.interpolate([x_cross, ximat], ds.xp, ds.up, {}, 1, 1, ...
        'Uncertainty', uncertainty, 'UpdateTraining', training);
    % extract cross validation data
    u_cross_recon   = recon.velocity(:, 1:n_cross);
    u_cross_uncertainty= recon.uncertainty(:, 1:n_cross);
    recon.velocity(:,1:n_cross) = [];
    recon.uncertainty(:,1:n_cross)=[];
    % extract velocity field reconstruction
    ui_recon        = permute(reshape(recon.velocity   , [3 n_grid]), [2 3 4 1]);
    ui_uncertainty  = permute(reshape(recon.uncertainty, [3 n_grid]), [2 3 4 1]);
    toc(t_interp);
    % save in structure
    ds.ui_recon     = ui_recon;           % estimated velocity field
    ds.ui_uncertainty=ui_uncertainty;     % uncertainty in estimated field
    ds.up_noise     = recon.vel_noise;    % estimate of noise in input data
    ds.up_noise_var = recon.vel_noise_var;% mean square noise in input data
    % cross-validation data
    ds.x_cross      = x_cross;
    ds.u_cross_recon= u_cross_recon;
    ds.u_cross_ref  = u_cross_ref;
    ds.u_cross_uncertainty=u_cross_uncertainty;
    ds.n_cross      = n_cross;

    %% report cross-validatoin statistics
    u_cross_error   = u_cross_recon - u_cross_ref;
    u_cross_rms     = rms(u_cross_error,2);
    fprintf('   cross-validation error %0.2f %0.2f %0.2f mm/s (%d particles)\n', u_cross_rms, n_cross);

    %% save reconstruction to file
    recon_file      = sprintf(recon_pat, src_dir, dset, epoch, s);
    fprintf('   saving reconstruction to %s\n', recon_file);
    recon_dir       = fileparts(recon_file);
    if exist(recon_dir, 'dir') == 0
        mkdir(recon_dir);
    end
    save(recon_file, '-struct', 'ds');
end

%% save to file
if training
    % create model corresponding to the next epoch
    update_dir      = fileparts(update_file);
    if ~exist(update_dir,'dir')
        mkdir(update_dir);
    end
    fprintf('saving to %s\n', update_file);
    % update details of input files
    fs.src_dir      = src_dir;
    fs.input_pat    = input_pat;
    fs.sample_range = sample_range;
    fs.correlation  = correlation;
    save(update_file, '-struct', 'fs', '-v7.3');
    fprintf('done\n');
end

%% display reconstruction in 3D
xp_sel  = ds.xp{1};
up_sel  = ds.up{1};
scale   = 0.05;
c       = 1;

figure(1);
clf;
plot3(xp_sel(1,:), xp_sel(2,:), xp_sel(3,:), 'ko', 'markerfacecolor', 'k', 'markersize', 4);
hold on;
quiver3sc(xp_sel(1,:), xp_sel(2,:), xp_sel(3,:), ...
    up_sel(1,:), up_sel(2,:), up_sel(3,:), scale, 'k-');

h_slice = slicen(x1vec, x2vec, x3vec, ui_recon(:,:,:,c), x1vec([1 end]), x2vec(end), x3vec(end));
set(h_slice, 'EdgeColor', 'k', 'FaceColor', 'interp');

axis equal xy;
xlim(x1vec([1 end]));
ylim(x2vec([1 end]));
zlim(x3vec([1 end]));
view(30,-60);
camup([1 0 0]);
box on;
xlabel('$x$ [mm]', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$y$ [mm]', 'interpreter', 'latex', 'fontsize', font_size);
zlabel('$z$ [mm]', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
cb=colorbar;
colormap(redblue);
title(cb,'$v/U_b$', 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);

%% display slice in 2D
figure(2);
clf;
c       = 2;
scale   =.07;
ix3     = round(length(x3vec)/2);
bg      = ui_recon(:,:,ix3,c);

% background
h = pcolor(x2vec, x1vec, bg);
set(h,'edgecolor', 'none', 'FaceColor', 'interp');
hold on;
% reconstructed vectors
quiversc(x2m(:,:,ix3), x1m(:,:,ix3), ui_recon(:,:,ix3,2), ui_recon(:,:,ix3,1), scale, 'k');
% data points
plot(xp_sel(2,:), xp_sel(1,:), 'ko', 'markerfacecolor', 'k', 'markersize', 4);
%quiversc(xp_sel(2,:), xp_sel(1,:), up_sel(2,:), up_sel(1,:), scale, 'r');

axis equal tight xy;
cb=colorbar;
colormap(redblue);
xlim(x2vec([1 end]));
ylim(x1vec([1 end]));
caxis([0 180]);
title(cb,'$U$ [mm/s]', 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
colormap(brewermap(64,'PuBu'))

ylabel('$y$ [mm]', 'interpreter', 'latex', 'fontsize', font_size);
xlabel('$x$ [mm]', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);

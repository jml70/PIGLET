%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
% perform Kriging reconstruction of turbulent channel flow
addpath([pwd '/../shenfun']);
addpath([pwd '/../misc']);
makepath;

%% input parameters
src_dir         = 'L:\shenfun\Re180\';
if isunix
    src_dir     = '/scratch/jml1g18/tcf/Re180/';
end

input_pat       = '%s/%s/../../t%06d/s%04d-noise1.mat';
% correl_pat      = '%s/%s/noise1/360/epoch%d/../reference/GPModel.mat';
% recon_pat       = '%s/%s/noise1/360/epoch%d/../reference/t%06d/s%04d-v4.mat';
correl_pat      = '%s/%s/epoch%d/GPModel.mat';
update_pat      = '%s/%s/epoch%d/GPModel-t%06d-s%04d.mat';
recon_pat       = '%s/%s/epoch%d/t%06d/s%04d-exactyolo.mat';

epoch           = 5;                % training epoch
dset            = 'downsample32x/noise1/360u';

font_size       = 20;

uncertainty     = true;            % evaluate kriging uncertainty
robust          = false;           % use robust fitting?
approximate     = false;            % use approximate kernel
training        = false;            % update training data?

maxpart         = 5000;             % number of particles for approx first guess
maxiter         = 500;              % number of iterations for approx solution

trecon          = 50e3;%:2500:60e3;   % timesteps to perform reconstructions for; if not set or empty, is loaded from model
subdomain_range = 1;%1:72;             % range of datasets to process
b_cache_correlation= false;         % if available, use previously loaded correlation object

%% load parameters from environment variables
if ~isempty(getenv('SLURM_ARRAY_TASK_ID'))
    slurm_task_id   = str2double(getenv('SLURM_ARRAY_TASK_ID'));
    slurm_chunk_size= 1;
    if ~isempty(getenv('SLURM_ARRAY_CHUNK_SIZE'))
        slurm_chunk_size= str2double(getenv('SLURM_ARRAY_CHUNK_SIZE'));
    end
    subdomain_range = reshape(subdomain_range, [], slurm_chunk_size);
    subdomain_range = subdomain_range(slurm_task_id,:);
else
    %subdomain_range = subdomain_range(1);
    %trecon          = trecon(1);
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
fprintf('loading twopoint correlation from %s\n', correl_file);
if exist('correlation', 'var') ~= 0 && b_cache_correlation
    warning('using previously loaded correlation object');
else
    fs              = load(correl_file);
    correlation     = fs.correlation;
    if exist('trecon','var') == 0 || isempty(trecon)
        trecon      = fs.tstep;
    end
    clear fs;
end

fprintf('updated model will be saved to:\n')
update_file     = sprintf(update_pat, src_dir, dset, epoch, trecon(1), subdomain_range(1));
fprintf('%s\n', update_file);
%warning('manual override of noise variance')
%correlation.noiseVariance=1e-4;

%% reset training data
correlation.resetKernelTrainingData(epoch);

%% iterate over timestep and subdomain
fprintf('reconstructing timesteps:\n');
disp(trecon);
fprintf('reconstructing subdomains:\n');
disp(subdomain_range);

for tstep = trecon
    %% iterate over subdomains
    for s = subdomain_range
        %% load input
        input_file      = sprintf(input_pat, src_dir, dset, tstep, s);
        fprintf('t=%6d, s=%3d\n', tstep, s);
        fprintf('   loading particle cloud: %s\n', input_file);
        ds              = load(input_file);
        ds.correl_file  = correl_file;% save which correlation object was used for Kriging
        ds.input_file   = input_file;
        
        %% differentiate trajectory
        assert(length(ds.xp) == 2);
        n_p0            = size(ds.xp{1}, 2);
        ds.up           = {    (ds.xp{2} - ds.xp{1})/(ds.t(2)-ds.t(1))};
        ds.xp           = {1/2*(ds.xp{2} + ds.xp{1})};

        %% artificially delete particles
        %bottom          = ds.xp{1}(1,:) > -.2;
        %ds.xp           = {ds.xp{1}(:,~bottom)};
        %ds.up           = {ds.up{1}(:,~bottom)};

        %% define grid for reconstruction
        % use x1 grid defined by correlation object
        %ds.x1vec        = correlation.x1vec;
        ds.x2vec        = ds.x2ref;
        ds.x3vec        = ds.x3ref;
        ds.x1vec        = linspace(-1,0,length(ds.x1ref));
        %ds.x2vec        = ds.x2ref;
        %ds.x3vec        = ds.x3ref;
        [x1m,x2m,x3m]   = ndgrid(ds.x1vec, ds.x2vec, ds.x3vec);
        n_grid          = size(x1m);
        ximat           = [x1m(:) x2m(:) x3m(:)].';

        %% reconstruct
        fprintf('   kriging reconstruction:\n');
        t_interp = tic;
            % recon           = correlation.interpolateDFT(ximat, ...
            %     ds.xp{1}, ds.up{1}, nan*ds.xp{1}, ...
            %     'Pmax', maxpart, 'max_iter', maxiter);
        recon           = correlation.interpolate(ximat, ds.xp, ds.up, 1, 1, ...
            'ApproximateKernel', approximate, ...
            'Robust', robust, ...
            'RobustThreshold', 4, 'KernelThreshold', 4, ...
            'Uncertainty', uncertainty, 'UpdateTraining', training);

        ui_recon        = permute(reshape(recon.velocity   , [3 n_grid]), [2 3 4 1]);
        ui_uncertainty  = permute(reshape(recon.uncertainty, [3 n_grid]), [2 3 4 1]);
        toc(t_interp);
        % save in structure
        ds.ui_recon     = ui_recon;           % estimated velocity field
        ds.ui_uncertainty=ui_uncertainty;     % uncertainty in estimated field
        ds.up_noise     = recon.vel_noise;    % estimate of noise in input data
        ds.up_noise_var = recon.vel_noise_var;% mean square noise in input data

        %% save reconstruction to file
        recon_file      = sprintf(recon_pat, src_dir, dset, epoch, tstep, s);
        fprintf('   saving reconstruction to %s\n', recon_file);
        recon_dir       = fileparts(recon_file);
        if exist(recon_dir, 'dir') == 0
            mkdir(recon_dir);
        end
        save(recon_file, '-struct', 'ds');
    end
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
    fs.flow         = ds.flow;      
    fs.src_dir      = src_dir;
    fs.input_pat    = input_pat;
    fs.subdomain_range=subdomain_range;
    fs.tstep        = trecon;
    fs.correlation  = correlation;
    save(update_file, '-struct', 'fs', '-v7.3');
    fprintf('done\n');
end

%% quit here on cluster
if isunix
    return;
end

%% interpolate reference on reconstruction grid
xp_sel=ds.xp{1};
up_sel=ds.up{1};
x1vec=ds.x1vec;
x2vec=ds.x2vec;
x3vec=ds.x3vec;
[x1m,x2m,x3m]   = ndgrid(x1vec, x2vec, x3vec);
ui_ref = zeros(size(ui_recon));
for c=1:3
    ui_ref(:,:,:,c) = interpn(ds.x1ref, ds.x2ref, ds.x3ref, ds.ui_ref(:,:,:,c), x1m, x2m, x3m, 'spline');
end
ui_error = ui_recon-ui_ref;
ui_mse_profile=squeeze(mean(ui_error.^2,[2 3]));
ui_uncertainty_profile=squeeze(mean(ui_uncertainty,[2 3]));

%% display reconstruction in 3D
figure(1);
clf;
scale=0.05;
plot3(xp_sel(1,:), xp_sel(2,:), xp_sel(3,:), 'ko', 'markerfacecolor', 'k', 'markersize', 4);
hold on;
quiver3sc(xp_sel(1,:), xp_sel(2,:), xp_sel(3,:), ...
    up_sel(1,:), up_sel(2,:), up_sel(3,:), scale, 'k-');

c = 1;
h_slice = slicen(x1vec, x2vec, x3vec, ui_recon(:,:,:,c), x1vec([1 end]), x2vec(end), x3vec(end));
set(h_slice, 'EdgeColor', 'k', 'FaceColor', 'interp');

axis equal xy;
xlim(x1vec([1 end]));
ylim(x2vec([1 end]));
zlim(x3vec([1 end]));
view(30,-60);
camup([1 0 0]);
box on;
xlabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$x/h$', 'interpreter', 'latex', 'fontsize', font_size);
zlabel('$z/h$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
cb=colorbar;
caxis([-1 1]*.1);
colormap(redblue);
title(cb,'$v/U_b$', 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);

%% display slice in 2D
figure(2);
clf;
c = 2;
ix3=find(x3vec==0);
scale=.05;
bg = ui_error(:,:,ix3,c);

% background
h = pcolor(x2vec, x1vec, bg);
set(h,'edgecolor', 'none', 'FaceColor', 'interp');
hold on;
% reconstructed vectors
quiversc(x2m(:,:,ix3), x1m(:,:,ix3), ui_recon(:,:,ix3,2), ui_recon(:,:,ix3,1), scale, 'r-');
% reference vectors
quiversc(x2m(:,:,ix3), x1m(:,:,ix3), ui_ref(:,:,ix3,2), ui_ref(:,:,ix3,1), scale, 'k-');
% data points
plot(xp_sel(2,:), xp_sel(1,:), 'ro', 'markerfacecolor', 'r', 'markersize', 4);
%quiversc(xp_sel(2,:), xp_sel(1,:), up_sel(2,:), up_sel(1,:), scale, 'r');

axis equal tight xy;
cb=colorbar;
colormap(redblue);
caxis([-1 1]*0.2);
xlim(x2vec([1 end]));
ylim(x1vec([1 end]));
title(cb,'$\Delta u/U_b$', 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);

ylabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
xlabel('$x/h$', 'interpreter', 'latex', 'fontsize', font_size);
title('Reconstruction Error', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);

%% plot error profile
figure(3);
clf;
plot(x1vec, ui_mse_profile, '-');
hold on
plot(x1vec, ui_uncertainty_profile, '--');
set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
xlabel('$y/h$','interpreter','latex','fontsize',font_size);
ylabel('RMS error $\langle\Delta u^2\rangle$','interpreter','latex','fontsize',font_size);
%ylabel('RMS error $\langle\Delta u^2\rangle^{1/2}$','interpreter','latex','fontsize',font_size);

drawnow;
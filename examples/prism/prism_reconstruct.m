%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
% perform GP reconstruction of flow behind a square cylinder using
% homogeneous gaussian process model

%% input parameters
% Update this path with the path to the Square Prism sample data
src_dir         = 'L:\ptvdata\PIGLET\prism\';
% range of datasets to process, leave empty if obtained from model
src_range       = 1:120;              
% specify the pattern under which the input data are saved
input_pat       = '%s/%s/s%04d.mat';
% specify the file pattern under which the output data are saved
recon_pat       = '%s/%s/epoch%d/t%05d-Exact.mat';
% specify the pattern used to load the Gaussian process model
model_pat       = '%s/%s/epoch%d/HomogeneousGP.mat';
% specify where an updated model containing training data will be saved
update_pat      = '%s/%s/epoch%d/HomogeneousGP-t%05d.mat';
% specify the training epoch, or -1 for latest
epoch           = 0;
% specify the dataset 
dset            = 'DS10/';

% multithreading options: specify number of threads/process for parfor
if ispc
    n_threads_per_process = 3;       
else
    n_threads_per_process = 3;
end

% GPR parameters
use_acceleration= false;            % use acceleration?
n_max_iter      = 1000;             % maximum number of iterations for MAP estimate
n_p_max         = 12e3;            % max number of particles for MAP first guesss
n_edge          = 10;              % number of points used to represent prism edge
addbc           = false;           % add points on boundary?
ensemble_size   = 30;              % number of realisations for ensemble
robust          = false;           % use robust regression?
robust_threshold= 4;               % z-score threshold for robust regression
training        = true;            % update training data?
update_after    = true;            % update the model after training complete?
uncertainty     = true;            % evaluate regression uncertainty
ensemble        = true ;           % save ensemble of reconstructed velocity fields to file afterwards?

% font size used for debug plots
font_size       = 20;

%% check compatibility of options
if use_acceleration
    training     = false;
    update_after = false;
    uncertainty  = false;
    warning('MAP algorithm to use acceleration cannot update training data or compute uncertainty');
end

%% load parameters from environment variables
if ~isempty(getenv('DATASET'))
    dset = getenv('DATASET');
end

if ~isempty(getenv('EPOCH'))
    epoch = str2num(getenv('EPOCH'));
end

%% start parallel pool
pool            = gcp('nocreate');
if isempty(pool) 
    n_cores     = feature('numcores');
    n_workers   = floor(n_cores / n_threads_per_process);
    pool        = parpool('Processes', n_workers);
    maxNumCompThreads(n_threads_per_process);
end
setenv('OMP_NUM_THREADS', num2str(maxNumCompThreads));

%% load gaussian process model from file
model_file_fun = @(epoch) sprintf(model_pat, src_dir, dset, epoch);
if epoch < 0
    fprintf('Searching for latest epoch... ');
    [epoch,model_in]=find_last_file(model_file_fun, 0);
    fprintf('found epoch %d\n', epoch);
else
    model_in    = model_file_fun(epoch);
end
model_file      = sprintf(model_pat, src_dir, dset, epoch);
fprintf('loading model from %s\n', model_file);
fs              = load(model_file);
gpmodel         = fs.gpmodel;
x1vec           = fs.x1vec;
x2vec           = fs.x2vec;
x3vec           = fs.x3vec;
src_range_model = fs.src_range;

%% get range of data to process
if isempty(src_range)
    src_range        = fs.src_range;
    fprintf('sample range set by model: %d, %d ... %d\n', src_range([1 2 end]));
end
% reduce range of data for processing on cluster
if ~isempty(getenv('SLURM_ARRAY_TASK_ID'))
    slurm_task_id   = str2double(getenv('SLURM_ARRAY_TASK_ID'));
    slurm_array_size= 1;
    if ~isempty(getenv('SLURM_ARRAY_SIZE'))
        slurm_array_size= str2double(getenv('SLURM_ARRAY_SIZE'));
    end
    src_range     = src_range(slurm_task_id : slurm_array_size : end);
end

%% specify to save model
fprintf('updated model will be saved to:\n')
update_file     = sprintf(update_pat, src_dir, dset, epoch, src_range(1));
fprintf('%s\n', update_file);

%% override noise variance
input_file      = sprintf(input_pat, src_dir, dset, src_range(1));
fprintf('   loading prototype field %s\n', input_file);
ds              = load(input_file);

warning('manual override of acceleration noise');
gpmodel.accNoiseVariance = [6.764e+04; 7.752e+04; 9.596e+05];

%% reset training data
gpmodel.resetKernelTrainingData();

%% iterate over samples
fprintf('reconstructing %d samples:\n', length(src_range));
disp(src_range);

%% launch multiple processes 
trained_models          = [];
spmd(pool) % comment out to execute without parallel processing
    %% initialise parallel environment
    maxNumCompThreads(n_threads_per_process);

    %% iterate over samples
    for sidx = spmdIndex : spmdSize : length(src_range)
        s               = src_range(sidx);
        %% load input
        t_sample        = tic;
        input_file      = sprintf(input_pat, src_dir, dset, s);
        fprintf('sample=%3d\n', s);
        fprintf('   loading particle cloud: %s\n', input_file);
        ds              = load(input_file);
        ds.model_file   = model_file;% save which correlation object was used for Kriging
        ds.input_file   = input_file;
        n_p_train       = size(ds.xp{1}, 2);
        pos             = ds.xp{1};
        vel             = ds.up{1};
        acc             = ds.ap{1};
    
        %% define grid for reconstruction
        ds.x1vec        = x1vec;
        ds.x2vec        = x2vec;
        ds.x3vec        = x3vec;
        [x1m,x2m,x3m]   = ndgrid(ds.x1vec, ds.x2vec, ds.x3vec);
        n_grid          = size(x1m);
        xquery          = [x1m(:) x2m(:) x3m(:)].';

        %% add prism boundary condition
        if addbc
            % add points on edge of square at [-H/2,+H/2],[-H/2,+H/2]
            [x1bc,x2bc,x3bc]= ndgrid(linspace(-H/2,H/2,n_edge), -H/2, gpmodel.x3vec);
            x_bc1           = [x1bc(:) x2bc(:) x3bc(:)]';
            [x1bc,x2bc,x3bc]= ndgrid(linspace(-H/2,H/2,n_edge), +H/2, gpmodel.x3vec);
            x_bc2           = [x1bc(:) x2bc(:) x3bc(:)]';
            [x1bc,x2bc,x3bc]= ndgrid(-H/2, linspace(-H/2,H/2,n_edge), gpmodel.x3vec);
            x_bc3           = [x1bc(:) x2bc(:) x3bc(:)]';
            [x1bc,x2bc,x3bc]= ndgrid(+H/2, linspace(-H/2,H/2,n_edge), gpmodel.x3vec);
            x_bc4           = [x1bc(:) x2bc(:) x3bc(:)]';
            x_bc            = [x_bc1, x_bc2, x_bc3, x_bc4];
            u_bc            = zeros(size(x_bc));
            a_bc            = zeros(size(x_bc));
            n_bc            = size(x_bc, 2);
            % concatenate
            pos             = cat(2, pos, x_bc);
            vel             = cat(2, vel, u_bc);
            acc             = cat(2, acc, a_bc);
            fprintf('   added %d points to represent prism boundary at [-H/2,H/2],[-H/2,H/2]\n', n_bc);
        end
    
        %% reconstruct
        fprintf('   Gaussian process reconstruction:\n');
        t_interp        = tic;
        % cross-validation data
        n_cross         = size(ds.xp_ref{1}, 2);
        x_cross         = ds.xp_ref{1};
        u_cross_ref     = ds.up_ref{1};
        % reconstruct
        if use_acceleration
            % reconstruct using MAP algorithm
            recon       = gpmodel.predict(...
                [x_cross, xquery], ...
                pos, vel, acc, ...
                'MAP', ...
                'm', 5, ...
                'MaxIterations', n_max_iter, ...
                'Pmax', n_p_max);
        else
            % reconstruct using exact algorithm
            recon           = gpmodel.predict([x_cross, xquery], ...
                pos, vel, [], ...
                'Exact', ...
                'Robust', robust, 'RobustThreshold', robust_threshold, ...
                'Ensemble', ensemble, ...
                'EnsembleSize', ensemble_size, ...
                'EnsembleUncertainty', uncertainty, ...
                'EnsembleTraining', training);
        end
        ds.velNoiseVariance= gpmodel.noiseVariance;
        ds.accNoiseVariance= gpmodel.accNoiseVariance;
        % extract cross validation data
        ds.x_cross      = x_cross;
        ds.u_cross_ref  = u_cross_ref;
        ds.n_cross      = n_cross;
        ds.u_cross_recon= recon.velocity(:, 1:n_cross);
        ds.u_cross_uncertainty= recon.uncertainty(:, 1:n_cross);
        recon.velocity(:,1:n_cross) = [];
        recon.uncertainty(:,1:n_cross)=[];

        % extract velocity field reconstruction
        ds.ui_recon      = permute(reshape(recon.velocity   , [3 n_grid]), [2 3 4 1]); % estimated velocity field
        ds.ui_uncertainty= permute(reshape(recon.uncertainty, [3 n_grid]), [2 3 4 1]); % uncertainty in estimated field

        % save ensemble
        if recon.options.Ensemble && ensemble
            recon.ensemble.output(:,1:n_cross,:) = [];
            ds.ui_ensemble=reshape(recon.ensemble.output, 3, n_grid(1), n_grid(2), n_grid(3), []);
            ds.ui_ensemble=permute(ds.ui_ensemble, [2 3 4 1 5]);% nx,ny,nz,3,T
        else
            ds.ui_ensemble=ds.ui_recon;
        end
    
        % save options in structure
        ds.options      = recon.options;      % optional arguments passed to reconstruction
        ds.velNoiseVariance= gpmodel.noiseVariance;
        ds.accNoiseVariance= gpmodel.accNoiseVariance;
        ds.outlier      = recon.outlier;      % flag indicating if input is deemed an outlier
    
        %% solve for extras
        fprintf('   solving for velocity on tracers...\n');
        if isvector(recon.ensemble.meanWeights)
            ds.weights  = gpmodel.toTensorWeights(recon.ensemble.meanWeights, 'Normalised', false);
        else
            ds.weights  = recon.ensemble.meanWeights;
        end
        ds.up_recon     = gpmodel.designMatrixProduct(ds.weights, ds.xp{1});
        fprintf('   solving for acceleration field...\n');
        ds.a_recon      = gpmodel.acceleration(xquery, ds.weights);
        ds.a_recon      = permute(reshape(ds.a_recon ,[3 n_grid]), [2 3 4 1]);   
        % solve for acceleration on particles
        ds.ap_recon     = gpmodel.acceleration(ds.xp{1}, ds.weights);
        fprintf('   solving for pressure field...\n')
        % pressure is specified as p/rho
        ds.p_recon      = gpmodel.pressure(ds.weights, xquery);
        ds.p_recon      = reshape(ds.p_recon, n_grid);
        % comment this line if you want to save the weights
        ds              = rmfield(ds, 'weights');
    
        %% report cross-validation statistics
        u_cross_error   = ds.u_cross_recon - ds.u_cross_ref;
        u_cross_rms     = rms(u_cross_error,2);
        
        fprintf('   cross-validation error %0.2f %0.2f %0.2f mm/s (%d particles)\n', u_cross_rms, n_cross);
        for i = 1 : 3
           R_cross      = corrcoef(ds.u_cross_ref(i,:), ds.u_cross_recon(i,:)); 
           p_cross      = polyfit(ds.u_cross_recon(i,:), ds.u_cross_ref(i,:), 1);
           fprintf('   u_%d: u_ref = %+0.2f u_recon + %+0.2f (R^2 = %0.3f)\n', i, p_cross, R_cross(1,2));
        end
    
        %% save reconstruction to file
        recon_file      = sprintf(recon_pat, src_dir, dset, epoch, s);
        fprintf('   saving reconstruction to %s\n', recon_file);
        fprintf('   sample %d took %0.3fs\n', s, toc(t_sample));
        recon_dir       = fileparts(recon_file);
        if exist(recon_dir, 'dir') == 0
            mkdir(recon_dir);
        end
        save(recon_file, '-fromstruct', ds);
    end

    if training
        trained_models = gpmodel;
    end
end % comment out to execute without parallel processing

%% save to file
if training
    % accumulate 
    ds             = gather(ds); % an example field
    ds             = ds{1};
    trained_models = gather(trained_models);
    gpmodel        = trained_models{1};
    for i = 2 : length(trained_models)
        if isa(trained_models{i}, 'HomogeneousGP')
            gpmodel.accumulate(trained_models{i});
        else
            warning('not a HomogeneousGP at index %d', i);
            disp(trained_models{i});
        end
    end
    % create model corresponding to the next epoch
    update_dir      = fileparts(update_file);
    if ~exist(update_dir,'dir')
        mkdir(update_dir);
    end
    fprintf('saving to %s\n', update_file);
    % update details of input files
    fs.src_dir      = src_dir;
    fs.src_range    = src_range;
    fs.input_pat    = input_pat;
    fs.gpmodel      = gpmodel;
    fs.regression_options = ds.options;
    save(update_file, '-fromstruct', fs, '-v7.3');
    fprintf('done\n');
end

%% update model afterwards for next iteration
if training && update_after
    %% check if all samples have been processed
    % there might be a race condition here 
    % where all the files have been processed, but the update to the model
    % hasn't been written to disk yet
    n_samples_expected =  length(src_range_model);
    fprintf('--------------------------------------------------------------\n');
    fprintf('Processing complete\n');
    fprintf('Attempting to update model...\n');
    prism_update_homogeneous;
end

%% don't plot on cluster
if isunix
    return;
end
return;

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

h_slice = slicen(x1vec, x2vec, x3vec, ds.ui_recon(:,:,:,c), x1vec([1 end]), x2vec(end), x3vec(end));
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
colormap(parula);
title(cb,'$v/U_b$', 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);

%% display slice in 2D
figure(2);
clf;
c       = 2;
scale   =.07;
ix3     = round(length(x3vec)/2);
bg      = ds.ui_recon(:,:,ix3,c);

% background
h = pcolor(x2vec, x1vec, bg);
set(h,'edgecolor', 'none', 'FaceColor', 'interp');
hold on;
% reconstructed vectors
quiversc(x2m(:,:,ix3), x1m(:,:,ix3), ds.ui_recon(:,:,ix3,2), ds.ui_recon(:,:,ix3,1), scale, 'k');
% data points
plot(xp_sel(2,:), xp_sel(1,:), 'ko', 'markerfacecolor', 'k', 'markersize', 4);
%quiversc(xp_sel(2,:), xp_sel(1,:), up_sel(2,:), up_sel(1,:), scale, 'r');

axis equal tight xy;
cb=colorbar;
colormap(parula);
xlim(x2vec([1 end]));
ylim(x1vec([1 end]));
caxis([0 180]);
title(cb,'$U$ [mm/s]', 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);

ylabel('$y$ [mm]', 'interpreter', 'latex', 'fontsize', font_size);
xlabel('$x$ [mm]', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);

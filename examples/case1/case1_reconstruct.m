%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
% perform Kriging reconstruction of case 1 from data assimilation challenge
addpath([pwd '/../../../misc']);
addpath([pwd '/../../']);
makepath;

%% input parameters
if isunix
    src_dir     = '/scratch/jml1g18/DAChallenge/DA_CASE01_12092025/';
else
    src_dir     = 'L:\DAChallenge\DA_CASE01_12092025\';
end
dset            = 'DA_CASE01_TR/DA_CASE01_TR_ppp_0_050/CV10-SP/';
input_pat       = '%s/%s/s%04d.mat';
recon_pat       = '%s/%s/epoch%d/s%04d-nonlin.mat';
initial_pat     = '%s/%s/epoch%d/s%04d-Exact.mat';
model_pat       = '%s/%s/epoch%d/MirrorGP128.mat';
train_pat       = '%s/%s/epoch%d/MirrorGP128-t00000.mat';
tstep_range     = 24;% 0:6:48;%2:5:49;
epoch           = 5;%-1;    % epoch of model to use for reconstruction

% boundary conditions
b_apply_bc      = 1;    % apply no slip boundary condition?
n_bc_skip       = 4;    % skip every nth vector in applying bc

% reconstruction method
algorithm       = 'MAP';    % algorithm for reconstruction: Exact, PoE or MAP

% options for PoE and Exact GPR methods
checkoutput     = false;    % check output exists before processing
ensemble_training= true;    % add conditional ensemble to training data for Expectation-Maximisation routine?
ensemble_uncertainty=true; % evaluate uncertainty from ensemble
ensemble_size   = 30;       % if empty, use model default

% options for MAP method
b_use_acceleration=1;       % use acceleration information?
b_use_initial    = 1;       % use initial condition loaded from file
n_p_max_kernel  = 1;%50e3;   % maximum number of particles to for kernel with MAP/PoE method
n_max_iter      = 2000;      % maximum number of iterations for MLE

font_size       = 20;

%% load slurm vars for cluster
slurm_task_id   = str2double(getenv('SLURM_ARRAY_TASK_ID'));
slurm_n_tasks   = str2double(getenv('SLURM_ARRAY_N_TASKS'));
if ~isempty(getenv('DATASET'))
    dset        = getenv('DATASET');
end

if ~isnan(slurm_n_tasks) && ~isnan(slurm_task_id)
    n_per_task  = ceil(length(tstep_range) / slurm_n_tasks);
    task0       = (slurm_task_id-1)*n_per_task + 1;
    task1       = min(task0 + n_per_task - 1, length(tstep_range));
    tstep_range = tstep_range(1,task0:task1);

    fprintf('SLURM job %d of %d\n', slurm_task_id, slurm_n_tasks);
    fprintf('dataset: %s\n', dset);
    disp(tstep_range);
end

%% load correlation object from current epoch
if epoch < 0
    fprintf('Searching for latest epoch...\n');
    model_file_fun = @(epoch) sprintf(model_pat, src_dir, dset, epoch);
    epoch       = find_last_file(model_file_fun, 0);
    fprintf('latest model found at epoch %d\n', epoch);
end

%% load correlation from file
model_file      = sprintf(model_pat, src_dir, dset, epoch);
fprintf('loading twopoint correlation from %s\n', model_file);
fs              = load(model_file);
gpmodel         = fs.gpmodel;
gpmodel.nu      = 1e-6;
fs.flow.U_bulk  = 0.2;
flow            = fs.flow;
% specify mean body force
gpmodel.meanBodyForce = [1;0;0] * 2*flow.u_tau^2/flow.h;

fprintf('model size %d x %d x %d\n', gpmodel.n_x);
% cast kernelFactor to complex
% this accelerates calls to pagemtimes, which are 10x slower when
% kernelFactor is real-valued
gpmodel.kernelFactor = complex(gpmodel.kernelFactor);

% override noise
warning('manual override of noise');
% obtained from rms residual of spline filtering
gpmodel.noiseVariance       = [1.92e-7; 1.92e-7; 6.31e-7];
gpmodel.accNoiseVariance    = [4.60e-3; 4.60e-3; 15.1e-3];

% reset training data
gpmodel.resetKernelTrainingData();

%% iterate over timestep
for tstep = tstep_range
    %% check output
    recon_file      = sprintf(recon_pat, src_dir, dset, epoch, tstep);
    if checkoutput && exist(recon_file, 'file') ~= 0
        warning('output %s already exists, skipping', recon_file);
        continue;
    end

    %% load input
    input_file      = sprintf(input_pat, src_dir, dset, tstep);
    fprintf('t=%4d\n', tstep);
    fprintf('   loading particle cloud: %s\n', input_file);
    ds              = load(input_file);
    fprintf('   result will be saved to %s\n', recon_file);
    n_t             = 1;
    % details of model used for reconstruction
    ds.model_file   = model_file;
    ds.u_noise_var  = gpmodel.noiseVariance;
    ds.a_noise_var  = gpmodel.accNoiseVariance;
    flow            = ds.flow;
    ds.flow.U_bulk  = 0.2;% fix bug
    pos             = ds.xp{1};
    vel             = ds.up{1};
    acc             = ds.ap{1};
    if ~b_use_acceleration
        acc         = zeros(3,0);
    end

    %% define grid for reconstruction
    % use grid defined by reference
    [x1m,x2m,x3m]   = ndgrid(ds.x1vec, ds.x2vec, ds.x3vec);
    n_grid          = size(x1m);
    xquery_grid     = [x1m(:) x2m(:) x3m(:)].';
    % add cross-validation locations to queyr
    xquery          = [ds.xp_ref{1}, xquery_grid];

    %% apply boundary condition
    % generate pseudo-data which encode the no-slip boundary condition at
    % y=0 and z=0
    if b_apply_bc
        % y = 0 boundary condition
        [x1bc_y0,x2bc_y0,x3bc_y0] = ndgrid(gpmodel.x1vec(1:n_bc_skip:end), 0, gpmodel.x3vec(1:n_bc_skip:end));
        % z = 0 boundary condition
        [x1bc_z0,x2bc_z0,x3bc_z0] = ndgrid(gpmodel.x1vec(1:n_bc_skip:end), gpmodel.x2vec(1:n_bc_skip:end), 0);
        % create pseudo-data encoding boundary condition
        x_bc        = [x1bc_y0(:) x2bc_y0(:) x3bc_y0(:); x1bc_z0(:) x2bc_z0(:) x3bc_z0(:)].';
        U_bc        = zeros(size(x_bc));
        a_bc        = zeros(size(x_bc));
        n_bc        = size(x_bc,2);
        % add to observation
        pos         = cat(2, pos, x_bc);
        vel         = cat(2, vel, U_bc);
        if b_use_acceleration
            acc     = cat(2, acc, a_bc);
        end
        fprintf('   added %d points representing no-slip boundary condition\n', n_bc);
    end

    %% reconstruct
    fprintf('   GPR reconstruction:\n');
    % store parameters
    ds.model_file   = model_file;
    ds.t_recon      = ds.tstep0;
    ds.algorithm    = algorithm;
    ds.n_p_max_kernel=n_p_max_kernel;
    ds.n_max_iter   = n_max_iter;
    ds.b_apply_bc   = b_apply_bc;
    ds.n_bc_skip    = n_bc_skip;
    t_interp        = tic;
    if strcmpi(algorithm, 'Exact')
        % use exact Gaussian process regression to solve for mean and uncertainty of flow field at query points
        recon       = gpmodel.predict(xquery, pos, vel, acc, 'Exact', ...
            'EnsembleUncertainty', ensemble_uncertainty, ...
            'EnsembleTraining', ensemble_training, ...
            'EnsembleSize', ensemble_size);
    elseif strcmpi(algorithm, 'PoE')
        % product of experts estimate
        recon      = gpmodel.predict(xquery, pos, vel, acc, 'PoE', ...
            'PartitionMethod', 'random', ...
            'MaxInputSize', n_p_max_kernel, ...
            'Normalised', false, ...
            'EnsembleUncertainty', ensemble_uncertainty, ...
            'EnsembleTraining', ensemble_training, ...
            'EnsembleSize', ensemble_size);
    elseif strcmpi(algorithm, 'MAP')
        % Maximum a posteriori estimate
        % use approximate gradient descent algorithm to solve for
        % maximum likelihood estimate of flow field
        if b_use_initial
            initial_file= sprintf(initial_pat, src_dir, dset, epoch, tstep);
            fprintf('   using initial condition from %s\n', initial_file);
            ic      = load(initial_file);
            weights0= ic.weights;
        else
            weights0= [];
        end
        recon       = gpmodel.predict(xquery, pos, vel, acc, 'MAP', ...
            'Pmax', n_p_max_kernel, ...
            'MaxIterations', n_max_iter,...
            'MAPAlgorithm', 'quasi-newton', ...
            'InitialCondition', weights0);
        ds.pos0 = recon.pos0; % positions used for initial MAP estimate
    end
    ds.weights      = recon.ensemble.meanWeights;
    ds.options      = recon.options;

    %% store in structure
    % store uncertainty
    n_cross         = length(ds.xp_ref{1});
    ds.up_cross     = recon.velocity(:, 1:n_cross);
    ds.up_cross_uncertainty = recon.uncertainty(:, 1:n_cross);
    recon.velocity(:,1:n_cross) = [];
    recon.uncertainty(:,1:n_cross) = [];
    % store 
    ds.ui_recon     = permute(reshape(recon.velocity   , [3   n_grid]), [2 3 4 1]);
    ds.ui_uncertainty=permute(reshape(recon.uncertainty, [3   n_grid]), [2 3 4 1]);
        
    fprintf('   reconstruction took %0.1f s\n', toc(t_interp));

    %% solve for vgt, pressure and acceleration
    if isvector(ds.weights)
        ds.weights  = gpmodel.toTensorWeights(ds.weights, 'Normalised', false);
    end
    fprintf('   solving for velocity on tracers...\n');
    ds.up_recon     = gpmodel.designMatrixProduct(ds.weights, ds.xp{1});
    ds.up_cross     = gpmodel.designMatrixProduct(ds.weights, ds.xp_ref{1});
    fprintf('   solving for velocity gradient...\n')
    ds.vgt          = gpmodel.vgt(ds.weights, xquery_grid);
    ds.vgt          = permute(reshape(ds.vgt, [3 3 n_grid]), [3 4 5 1 2]);
    fprintf('   solving for acceleration field...\n');
    ds.a_recon      = gpmodel.acceleration(xquery_grid, ds.weights);
    ds.a_recon      = permute(reshape(ds.a_recon ,[3 n_grid]), [2 3 4 1]);   
    % solve for acceleration on particles
    % bug in DA challenge data means (u.grad u) is better predictor of
    % acceleration measured on trajectory
    ds.ap_recon     = gpmodel.acceleration(ds.xp{1}, ds.weights);
    ds.ac_recon     = gpmodel.convectiveAcceleration(ds.xp{1}, ds.weights);
    fprintf('   solving for pressure field...\n')
    ds.p_recon      = 1000*gpmodel.pressure(ds.weights, xquery_grid);
    ds.p_recon      = reshape(ds.p_recon, n_grid);
    % don't save weights
    if strcmpi(algorithm,'MAP') == false
        ds          = rmfield(ds,'weights');
    end

    %% report cross-validation statistics
    n_cross         = size(ds.up_ref{1},2);
    u_cross_error   = ds.up_cross - ds.up_ref{1};
    u_cross_rms     = rms(u_cross_error,2);
    u_cross_sigma   = sqrt(ds.up_cross_uncertainty + ds.u_noise_var);
    z_score         = u_cross_error ./ u_cross_sigma;
    z_score_ms      = mean(z_score.^2,2);
    
    fprintf('   cross-validation error %0.3f %0.3f %0.3f U_bulk (%d particles)\n', u_cross_rms/flow.U_bulk, n_cross);
    fprintf('   rms uncertainty:       %0.3f %0.3f %0.3f U_bulk\n', rms(u_cross_sigma,2)/flow.U_bulk);
    fprintf('   mean square z score:   %0.3f %0.3f %0.3f\n', z_score_ms);
    for i = 1 : 3
       R_cross      = corrcoef(ds.up_ref{1}(i,:), ds.up_cross(i,:)); 
       p_cross      = polyfit(ds.up_cross(i,:), ds.up_ref{1}(i,:), 1);
       fprintf('   u_%d: u_ref = %+0.2f u_recon + %+0.2f (R^2 = %0.3f)\n', i, p_cross, R_cross(1,2));
    end
    
    %% save reconstruction to file
    fprintf('   saving reconstruction to %s\n', recon_file);
    recon_dir       = fileparts(recon_file);
    if exist(recon_dir, 'dir') == 0
        mkdir(recon_dir);
    end
    save(recon_file, '-struct', 'ds', '-v7.3');
end

%% save updated model with training data from all reconstructions
if ensemble_training && strcmpi(algorithm, 'MAP') == false
    train_file      = sprintf(train_pat, src_dir, dset, epoch);
    fs.gpmodel      = gpmodel;
    fs.src_range    = tstep_range;
    fprintf('saving updated model with training data to %s\n', train_file);
    save(train_file, '-fromstruct', fs, '-v7.3');
    case1_update;
end

%% 
if isunix
    return;
end

%% cross-validation with reserved data points
xp_cv       = ds.xp_ref{1};
up_cv       = ds.up_ref{1};
n_cv        = size(xp_cv,2);
x1vec       = ds.x1vec;
x2vec       = ds.x2vec;
x3vec       = ds.x3vec;
up_interp   = zeros(size(xp_cv));
for c=1:3
    up_interp(c,:) = interpn(ds.x1vec, ds.x2vec, ds.x3vec, ...
        ds.ui_recon(:,:,:,c), ...
        xp_cv(1,:), xp_cv(2,:), xp_cv(3,:), 'spline');
end
ui_error    = up_interp - up_cv;
ui_error_rms= sqrt(mean(ui_error.^2, 2));
fprintf('cross-validation with %d points\n', n_cv);
fprintf('RMS error: %6.3f %6.3f %6.3f m/s\n', ui_error_rms);
fprintf('         : %6.3f %6.3f %6.3f U_bulk\n', ui_error_rms/flow.U_bulk);
fprintf('         : %6.3f %6.3f %6.3f sigma\n', ui_error_rms./gpmodel.noiseVariance.^0.5);

%% display reconstruction in 3D
figure(1);
clf;
showvec   = 0;
showslice = 1;

if showvec
    % cross-validation data points
    scale=0.02;
    plot3(xp_cv(1,:), xp_cv(2,:), xp_cv(3,:), 'ko', 'markerfacecolor', 'k', 'markersize', 4);
    hold on;
    % cross-validation as reference
    quiver3sc(xp_cv(1,:), xp_cv(2,:), xp_cv(3,:), ...
        up_cv(1,:), up_cv(2,:), up_cv(3,:), scale, 'k-');
    % reconstructed velocity
    quiver3sc(xp_cv(1,:), xp_cv(2,:), xp_cv(3,:), ...
        up_interp(1,:), up_interp(2,:), up_interp(3,:), scale, 'b-');
end

if showslice
    c = 1;
    rx= [1 50 101];
    ry= [100];
    rz= [100];
    h_slice = slicen(ds.x1vec, ds.x2vec, ds.x3vec, ...
        ds.ui_recon(:,:,:,c), ...
        ds.x1vec(rx), ds.x2vec(ry), ds.x3vec(rz));
    set(h_slice, 'EdgeColor', 'none', 'FaceColor', 'interp');
end

axis equal xy;
xlim(ds.x1vec([1 end]));
ylim(ds.x2vec([1 end]));
zlim(ds.x3vec([1 end]));
view(30,-60);
camup([1 0 0]);
box on;
xlabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$x/h$', 'interpreter', 'latex', 'fontsize', font_size);
zlabel('$z/h$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
cb=colorbar;
colormap(parula);
title(cb,'$v/U_b$', 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);

%% display slice in 2D
figure(2);
clf;
c   = 1;
ix1 = 50;
ix3 = 50;%find(x3vec==0);
scale=2;
bg   = squeeze(ds.ui_recon(ix1,:,:,c));

% background
h = pcolor(ds.x2vec/flow.h, ds.x3vec/flow.h, bg');
set(h,'edgecolor', 'none', 'FaceColor', 'interp');
hold on;
% reconstructed vectors
rx=1:2:length(x1vec);
ry=1:2:length(x2vec);
rz=1:2:length(x3vec);
quiversc(x2m(ix1,ry,rz)/flow.h, ...
    x3m(ix1,ry,rz)/flow.h, ...
    ds.ui_recon(ix1,ry,rz,2), ...
    ds.ui_recon(ix1,ry,rz,3), scale, 'k-');

axis equal tight xy;
cb=colorbar;
colormap(parula);
xlim([0 1]);
ylim([0 1]);
title(cb,'$u/U_b$', 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);

xlabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$z/h$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);

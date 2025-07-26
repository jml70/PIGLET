%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% train NaiveGP model on particle data
makepath;
addpath([pwd '/../misc']);

%% input parameters
if isunix
    sim_dir         = '/scratch/jml1g18/turtle/p512/';
else
    sim_dir         = 'L:\turtle\p512';
end
sim_name            = 'p512';
sim_pat             = '%s/%s.h5';
recon_pat           = '%s/downsample%dx/t%06d/s%04d-noise3.mat';
correl_pat          = '%s/downsample%dx/noise3/BlobGPModel_Taylor.mat';

b_use_gpu           = false; % use GPU acceleration if available
n_downsample        = 32;
n_rbf_per_side      = 8;
subdomain_range     = 1:8;
n_train_iter        = 10;

% range of input 
iter0               = 16352;%1024*9-32;             % iteration to begin with
iter1               = 16352;
iter0_range         = iter0 : 1024 : iter1;

b_debug_plot        = true && ~isunix;
font_size           = 24;

%% start parallel pool
n_gpu               = gpuDeviceCount('available');
b_use_gpu           = b_use_gpu & n_gpu > 0;
if b_use_gpu
    fprintf('Using GPU acceleration with %d workers\n', n_gpu);
    pool            = parpool('Processes', n_gpu);
    spmd
        dev         = gpuDevice();
        fprintf('Process %d using gpuDevice %d\n', spmdIndex, dev.Index);
    end
else
    if isempty(gcp('nocreate'))
        pool        = parpool('Processes');
    end
end

%% load hdf5 with statistics
sim_file            = sprintf(sim_pat, sim_dir, sim_name);
fprintf('loading simulation data from %s\n', sim_file);
flow                = turtle_parameters(sim_file);
n_iter	            = flow.iteration;
N		            = flow.N;
u_prime             = flow.u_prime;
noiseVariance       = (0.03*u_prime)^2;
taylorMicroscale    = sqrt(15*flow.nu*flow.u_prime^2 / flow.moments.dissipation(end));

%% load prototype velocity field
recon_file          = sprintf(recon_pat, sim_dir, n_downsample, iter0, subdomain_range(1));
fprintf('loading %s\n', recon_file);
ds                  = load(recon_file);
delta_iter          = ds.tstep - ds.tstep0;
tau                 = 0;%ds.t - ds.t0;
x1vec               = ds.x1ref;
x2vec               = ds.x2ref;
x3vec               = ds.x3ref;
dx1                 = mean(diff(x1vec));
dx2                 = mean(diff(x2vec));
dx3                 = mean(diff(x3vec));

% define timesteps to evaluate correlation functions
n_timestep          = length(iter0_range);
n_delta             = length(delta_iter);
k0                  = find(delta_iter == 0);
box_size            = ds.domain(1);

%% define mesh for RBF centers
dx                  = 2*pi/N;
dx_rbf              = box_size / n_rbf_per_side;
kernel_scale        = taylorMicroscale;%1.50*dx_rbf; % following Jeon et al. (2018) 

x1rbf               = (0.5:n_rbf_per_side) * dx_rbf;
x2rbf               = x1rbf;
x3rbf               = x1rbf;
[x1g,x2g,x3g]       = ndgrid(x1rbf, x2rbf, x3rbf);
X_centers           = [x1g(:) x2g(:) x3g(:)]';

%% define isotropic model
gp                  = BlobGP(X_centers, kernel_scale, noiseVariance);
gp.useGPU           = b_use_gpu;
gp.verbose          = false;% enable verbose output for debugging?
gp.initialiseKernel(u_prime^2);
x0                  = mean(X_centers,2);
K00                 = gp.kernelCovariance(x0, x0);
Kww_var             = mean(diag(gp.L_w))^2;

% where to save data?
correl_file         = sprintf(correl_pat, sim_dir, n_downsample);

%% add data 
for n = 1 : n_timestep
    it0             = iter0_range(n);
    %% iterate over subdomains
    for s = subdomain_range
        %% load particle velocity
        tic;
        recon_file  = sprintf(recon_pat, sim_dir, n_downsample, it0, s);
        fprintf('loading %s\n', recon_file);
        ds          = load(recon_file);
        n_t         = length(ds.t);

        %% differentiate trajectory
        assert(length(ds.xp) == 2);
        n_p0            = size(ds.xp{1}, 2);
        ds.up           = {    (ds.xp{2} - ds.xp{1})/(ds.t(2)-ds.t(1))};
        ds.xp           = {1/2*(ds.xp{2} + ds.xp{1})};
        ds.ap           = {zeros(size(ds.xp{1}))};
        ds.id           = {1:size(ds.xp{1},2)};

        %% add to correlation
        gp.addTrainingData(ds.xp{1}, ds.up{1});
        fprintf('[%3d / %3d] %d particles, took %0.2f s\n', ...
            s, length(subdomain_range), length(ds.xp{1}), toc);
    end
end

%% 4. Perform Optimization
fprintf('Performing hyperparameter optimization...\n');

optim_options = struct(...
    'x0_noise_var', noiseVariance, ...   % Initial guess for noise variance (sigma_eta_sq)
    'x0_weight_var', Kww_var, ...   % Initial guess for diagonal elements of L_w (squared)
    'maxIts', n_train_iter, ...          % Max iterations for L-BFGS-B (adjust as needed)
    'maxTot', 10*n_train_iter, ...         % Max total evaluations (adjust as needed)
    'printEvery', 1, ...       % Print progress every N iterations
    'factr', 1.0e7, ...         % Stopping criterion (optimality tolerance)
    'pgtol', 1.0e-5, ...        % Stopping criterion (projected gradient tolerance)
    'm', 5, ...                 % Number of corrections to approximate Hessian
    'logfile', 'lbfgsb_naive_gp.log', ... % Log file for L-BFGS-B output
    'fid', 1 ...                   % File ID for output (1 for console)
);

gp.trainDistributed(optim_options);

fprintf('Optimization finished.\n');

%% plot covariance in x-y plane
[x1g, x2g, x3g] = ndgrid(x1vec, x2vec, x0(3));
n_grid      = length(x1vec);
x_grid      = [x1g(:) x2g(:) x3g(:)]';
K_grid      = gp.kernelCovariance(x0, x_grid);
K_grid      = reshape(K_grid, [3 1 3 n_grid n_grid]);

figure(1);
clf;
layout=tiledlayout(1,3,'Padding','compact','TileSpacing','compact');
for i = 1 : 3
    nexttile;
    imagesc(x1vec, x2vec, squeeze(K_grid(i,1,i,:,:))' / u_prime^2);
    axis equal tight xy;
    colorbar;
    caxis([-1 1]*1.2);
    colormap redblue;
end


%% save 
fprintf('saving to %s\n', correl_file);
save(correl_file, '-v7.3', ...
    'sim_dir', 'recon_pat', 'subdomain_range', 'it0', 'delta_iter', 'gp');
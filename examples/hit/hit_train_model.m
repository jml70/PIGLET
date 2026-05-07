%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% build Gaussian process model from homogeneous isotropic turbulence data
addpath([pwd '/../../']);
makepath;

%% input parameters
if isunix
    sim_dir         = '/scratch/jml1g18/turtle/p512/';
else
    sim_dir         = 'L:\turtle\p512_decay\';
end
sim_name            = 'p512';
sim_pat             = '%s/%s.h5';
input_pat           = '%s/bigbox%dx/t%06d/s%04d-noise%d.mat';
model_pat           = '%s/bigbox%dx/noise%d/IsotropicGP.mat';

noise_level         = 1;
n_downsample        = 2;
sample_range        = 1:64;
n_p_train           = 16e3; % use fewer particles for training
iter0               = 16416;             % iteration to begin with
iter1               = 16416;
iter0_range         = iter0 : 1024 : iter1;
slurm_task_id       = getenv('SLURM_ARRAY_TASK_ID');
if ~isempty(slurm_task_id)
    slurm_task_id   = str2double(slurm_task_id);
    iter0_range     = iter0_range(slurm_task_id);
end
if ~isempty(getenv('DOWNSAMPLE'))
    n_downsample    = str2double(getenv('DOWNSAMPLE'));
end

b_debug_plot        = true && ~isunix;
font_size           = 24;

%% start parallel pool
pool                = gcp('nocreate');
if isempty(pool)
    pool            = parpool('Threads');
end

%% load hdf5 with statistics
sim_file            = sprintf(sim_pat, sim_dir, sim_name);
fprintf('loading simulation data from %s\n', sim_file);
flow                = turtle_parameters(sim_file);
n_iter	            = flow.iteration;
N		            = flow.N;

%% load prototype velocity field
input_file          = sprintf(input_pat, sim_dir, n_downsample, iter0, sample_range(1), noise_level);
fprintf('loading %s\n', input_file);
ds                  = load(input_file);
delta_iter          = ds.tstep - ds.tstep0;
tau                 = 0;%ds.t - ds.t0;
x1vec               = ds.x1ref;
x2vec               = ds.x2ref;
x3vec               = ds.x3ref;
dx1                 = mean(diff(x1vec));
dx2                 = mean(diff(x2vec));
dx3                 = mean(diff(x3vec));

% load stencils
Xstencil            = ds.Xstencil;
Ustencil            = ds.Ustencil;
Astencil            = ds.Astencil;

% define timesteps to evaluate correlation functions
n_timestep          = length(iter0_range);
n_delta             = length(delta_iter);
k0                  = find(delta_iter == 0);
box_size            = ds.domain(1);

%% define coordinate system for two-point correlations
dx                  = 2*pi/N;
kmax                = pi/dx;
x                   = (0:N-1)/N * 2*pi;

% bins for histogram
r_max               = sqrt(3)*box_size;
dr                  = 0.1 * dx; % fine grained histogram
r_edges             = 0 : dr : r_max;
rvec                = 1/2*(r_edges(1:end-1)+r_edges(2:end));
n_r                 = length(rvec);

% coordinate axis for two-point correlation
dk                  = pi/r_max;
xvec                = -r_max : dx : r_max;
n_x                 = length(xvec);

%n_k                 = ceil(r_max/dx);%1 + N/n_box_per_side;
kvec                = 1:256;%(0:n_k-1).'/(n_k-1) * kmax;

%% define isotropic model
gpmodel             = IsotropicGP(r_edges, tau, kvec);
% zero mean flow
U_mean              = zeros(length(x1vec),length(x2vec),length(x3vec),3);
gpmodel.setMeanFlow(U_mean, x1vec, x2vec, x3vec);
% store some statistics of the base flow in model
gpmodel.flow        = flow;
gpmodel.nu          = flow.nu;% Kinematic viscosity

% where to save data?
model_file          = sprintf(model_pat, sim_dir, n_downsample, noise_level);
model_dir           = fileparts(model_file);
if exist(model_dir, 'dir') == 0
    mkdir(model_dir);
end

%% evaluate correlation functions
for n = 1 : n_timestep
    it0             = iter0_range(n);
    %% iterate over subdomains
    for s = sample_range
        %% load particle velocity
        tic;
        input_file  = sprintf(input_pat, sim_dir, n_downsample, it0, s, noise_level);
        fprintf('loading %s\n', input_file);
        ds          = load(input_file);
        n_t         = length(ds.t);

        %% differentiate trajectory for two-pulses
        if length(ds.xp) == 2
            n_p0            = size(ds.xp{1}, 2);
            ds.up           = {    (ds.xp{2} - ds.xp{1})/(ds.t(2)-ds.t(1))};
            ds.xp           = {1/2*(ds.xp{2} + ds.xp{1})};
            ds.ap           = {zeros(size(ds.xp{1}))};
            ds.id           = {1:size(ds.xp{1},2)};
        end

        %% add to correlation
        rng = 1 : min(size(ds.xp{1},2), n_p_train);
        gpmodel.addTrainingData(ds.xp{1}(:,rng), ds.up{1}(:,rng), ds.id{1}(:,rng));
        fprintf('[%3d / %3d] %d particles, took %0.2f s\n', ...
            s, length(sample_range), length(ds.xp{1}), toc);
    end
end

%% save 
fprintf('saving to %s\n', model_file);
save(model_file, '-v7.3', ...
    'sim_dir', ...
    'input_pat', 'sample_range', 'iter0_range', ...
    'Xstencil', 'Ustencil', 'Astencil', ...
    'gpmodel');
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% build two point correlation from particle data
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
correl_pat          = '%s/downsample%dx/noise3/GPModel.mat';

n_downsample        = 2;
subdomain_range     = 1:512;
iter0               = 16352;             % iteration to begin with
iter1               = 16352;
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
kvec                = 0:2:256;%(0:n_k-1).'/(n_k-1) * kmax;

%% define isotropic model
correlation         = IsotropicGP(r_edges, tau, kvec);

% where to save data?
correl_file         = sprintf(correl_pat, sim_dir, n_downsample);

%% evaluate correlation functions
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
        correlation.addTrainingData(ds.xp, ds.up, ds.ap, ds.id);
        fprintf('[%3d / %3d] %d particles, took %0.2f s\n', ...
            s, length(subdomain_range), length(ds.xp{1}), toc);
    end
end

%% save 
% fprintf('saving to %s\n', correl_file);
% save(correl_file, '-v7.3', ...
%     'sim_dir', 'recon_pat', 'subdomain_range', 'it0', 'delta_iter', 'correlation');
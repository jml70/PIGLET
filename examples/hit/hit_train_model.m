%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% initialises a Gaussian process model from homogeneous isotropic turbulence
% builds fine-grained histograms of the two-point correlation function from particle data
% saves the model to disk for later use by hit_fit_model.m

%% input parameters
% change this path to where you have saved the PIGLET dataset
src_dir             = 'L:\ptvdata\PIGLET\hit\';
% specify which dataset to process
dataset             = 'bigbox32x/noise1/';
% specify where the metadata about this flow is saved
metadata_pat        = '%s/metadata.mat';
% this provides the pattern the input data are saved with
input_pat           = '%s/%s/input/s%04d.mat';
% this provides the pattern the trained model will be saved to
model_pat           = '%s/%s/models/IsotropicGP.mat';
% specify the range of samples used for training fine-grained histogram
sample_range        = 1:64;
% use this parameter to limit number of particles used for training
n_p_max             = 16e3; 

%% start parallel pool
pool                = gcp('nocreate');
if isempty(pool)
    pool            = parpool('Threads');
end

%% load flow metadata
meta_file           = sprintf(metadata_pat, src_dir);
fprintf('loading metadata from %s\n', meta_file);
flow                = load(meta_file);
n_iter	            = flow.iteration;
N		            = flow.N;

%% load prototype velocity field
input_file          = sprintf(input_pat, src_dir, dataset, sample_range(1));
fprintf('loading %s\n', input_file);
ds                  = load(input_file);
delta_iter          = ds.tstep - ds.tstep0;
tau                 = 0;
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
% define wavenumber axis for isotropic model
kvec                = 1:256;

%% define isotropic model
gpmodel             = IsotropicGP(r_edges, tau, kvec);
% zero mean flow
U_mean              = zeros(length(x1vec),length(x2vec),length(x3vec),3);
gpmodel.setMeanFlow(U_mean, x1vec, x2vec, x3vec);
% store some statistics of the base flow in model
gpmodel.flow        = flow;
gpmodel.nu          = flow.nu;% Kinematic viscosity

% where to save data?
model_file          = sprintf(model_pat, src_dir, dataset);
model_dir           = fileparts(model_file);
if exist(model_dir, 'dir') == 0
    mkdir(model_dir);
end

%% iterate over subdomains
for s = sample_range
    %% load particle velocity
    tic;
    input_file  = sprintf(input_pat, src_dir, dataset, s);
    fprintf('loading %s\n', input_file);
    ds          = load(input_file);
    n_t         = length(ds.t);

    %% add to correlation
    rng         = 1 : min(size(ds.xp{1},2), n_p_max);
    gpmodel.addTrainingData(ds.xp{1}(:,rng), ds.up{1}(:,rng), ds.id{1}(:,rng));
    fprintf('[%3d / %3d] %d particles, took %0.2f s\n', ...
        s, length(sample_range), length(ds.xp{1}), toc);
end

%% save 
fprintf('saving to %s\n', model_file);
save(model_file, '-v7.3', ...
    'src_dir', ...
    'input_pat', 'sample_range', ...
    'Xstencil', 'Ustencil', 'Astencil', ...
    'gpmodel');
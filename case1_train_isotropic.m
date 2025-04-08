%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% build two point correlation from particle data
makepath;
addpath([pwd '/../misc']);

%% input parameters
src_dir             = 'L:\DAChallenge\DA_CASE01\DA_CASE01_TR\DA_CASE01_TR_ppp_0_010';
src_pat             = '%s/s%04d-fluctuation.mat';
correl_pat          = '%s/GPModel.mat';

tstep_range         = 0:1:48;

b_debug_plot        = true && ~isunix;
font_size           = 24;

%% start parallel pool
pool                = gcp('nocreate');
if isempty(pool)
    pool            = parpool('Threads');
end

%% load prototype velocity field
n_timestep          = length(tstep_range);
src_file            = sprintf(src_pat, src_dir, tstep_range(1));
fprintf('loading %s\n', src_file);
ds                  = load(src_file);
tau                 = 0;
x1vec               = ds.x1vec;
x2vec               = ds.x2vec;
x3vec               = ds.x3vec;
dx1                 = mean(diff(x1vec));
dx2                 = mean(diff(x2vec));
dx3                 = mean(diff(x3vec));

box_size            = ds.domain(1);

%% define coordinate system for two-point correlations

% bins for histogram
r_max               = box_size*2;           % maximum correlation scale
dr                  = 0.1 * dx1;            % fine grained histogram
r_edges             = 0 : dr : r_max;
rvec                = 1/2*(r_edges(1:end-1)+r_edges(2:end));
n_r                 = length(rvec);

% coordinate axis for two-point correlation
kmax                = 2*pi/dx1;               % largest wavenumber
kmin                = 2*pi / (2*box_size);    % smallest wavenumber, largest wavelength
n_k                 = kmax/kmin;
kvec                = (0:n_k-1).'/(n_k-1) * kmax;

%% define isotropic model
correlation         = IsotropicGP(r_edges, tau, kvec);

% where to save data?
correl_file         = sprintf(correl_pat, src_dir);

%% evaluate correlation functions
for n = 1 : n_timestep
    it0             = tstep_range(n);

    %% load particle velocity
    tic;
    src_file        = sprintf(src_pat, src_dir, it0);
    fprintf('loading %s\n', src_file);
    ds              = load(src_file);
    n_t             = 1;
    n_p             = size(ds.xp{1},2);
    ds.ap           = {0*ds.up{1}};% zero acceleration
    flow            = ds.flow;

    %% add to correlation
    correlation.addTrainingData(ds.xp, ds.uprime, ds.ap, {1:n_p});
    fprintf('[%3d / %3d] %d particles, took %0.2f s\n', ...
        n, n_timestep, length(ds.xp{1}), toc);
end

%% save 
fprintf('saving to %s\n', correl_file);
save(correl_file, '-v7.3', ...
    'src_dir', ...
    'src_pat', ...
    'flow', ...
    'tstep_range', ...
    'correlation');
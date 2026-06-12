%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% build two point gpmodel from particle data
addpath([pwd '/../../']);
makepath;

%% input parameters
% replace src_dir with your path to the DA Challenge Dataset 
src_dir             = 'L:\DAChallenge\DA_CASE01_12092025\DA_CASE01_TR\DA_CASE01_TR_ppp_0_010';
% src_pat specifies the pattern used to load particle tracks
src_pat             = '%s/CV00-SP/s%04d.mat';
% src_range specifies the range of timesteps used for training the model
src_range           = 0:49;
% model_pat specifies where the pre-trained model will be saved to
model_pat           = '%s/../models/IsotropicGP-TR010.mat';
% mean_pat specifies where the mean velocity field will be loaded from
mean_pat            = '%s/../../MeanFlow.mat';
% n_grid specifies the resolution used to interpolate the mean flow field
n_grid              = [256 256 256];

%% start parallel pool
pool                = gcp('nocreate');
if isempty(pool)
    pool            = parpool('Threads');
end

%% load mean velocity field 
mean_file           = sprintf(mean_pat, src_dir);
fprintf('loading mean velocity from %s\n', mean_file);
fs                  = load(mean_file);
flow                = fs.flow;
duct                = fs.duct;

%% create reference structure with details about this flow
fprintf('mean flow statistics:\n');
fprintf('U_bulk = %0.3f m/s\n', flow.U_bulk);
fprintf('u_tau  = %0.3f m/s\n', flow.u_tau);
fprintf('delta_nu=%0.3f mm\n', flow.delta_nu*1e3);
fprintf('Re_tau = %0.0f\n', flow.h/flow.delta_nu);
fprintf('epsilon= %0.3g W/kg\n', flow.epsilon);
fprintf('eta    = %0.3g mm\n', flow.eta*1e3);

%% define grid for base velocity field
x1grid              = (0 : n_grid(1)-1) / n_grid(1) * flow.h;
x2grid              = x1grid;
x3grid              = x1grid;

%% load prototype velocity field
n_timestep          = length(src_range);
src_file            = sprintf(src_pat, src_dir, src_range(1));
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

%% define coordinate system for two-point gpmodels

% bins for histogram
r_max               = box_size*2;           % maximum gpmodel scale
dr                  = 0.1 * dx1;            % fine grained histogram
r_edges             = 0 : dr : r_max;
rvec                = 1/2*(r_edges(1:end-1)+r_edges(2:end));
n_r                 = length(rvec);

% coordinate axis for two-point gpmodel
% kmax                = pi/dx1;               % largest wavenumber
% kmin                = 2*pi / (2*box_size);    % smallest wavenumber, largest wavelength
% n_k                 = kmax/kmin;
% kvec                = (1:n_k-1).'/(n_k-1) * kmax;
kvec                = (1:n_grid(1)) * 2*pi/(2*flow.h);
kmax                = kvec(end);
kmin                = kvec(1);
n_k                 = n_grid(1);

%% define isotropic model
gpmodel         = IsotropicGP(r_edges, tau, kvec);
% define mean flow field, interpolated from DNS reference
gpmodel.x1vec   = x1grid;
gpmodel.x2vec   = x2grid;
gpmodel.x3vec   = x3grid;
gpmodel.n_x     = n_grid;
[x1g,x2g,x3g]   = ndgrid(gpmodel.x1vec, gpmodel.x2vec, gpmodel.x3vec);
xquery          = [x1g(:) x2g(:) x3g(:)].'; % 3,N
gpmodel.U_mean  = reshape(duct.meanFlow(xquery)', [n_grid 3]); % reshape n1*n2*n3,3 to n1,n2,n3,3
assert(~any(isnan(gpmodel.U_mean), 'all'), 'there were NaN in interpolation');
gpmodel.domain  = [ gpmodel.x1vec(1  ) gpmodel.x2vec(1  ) gpmodel.x3vec(1  );
                    gpmodel.x1vec(end) gpmodel.x2vec(end) gpmodel.x3vec(end)];
gpmodel.domainSize=gpmodel.domain(2,:) - gpmodel.domain(1,:);

% where to save data?
model_file          = sprintf(model_pat, src_dir);

%% evaluate gpmodel functions
for n = 1 : n_timestep
    it0             = src_range(n);

    %% load particle velocity
    tic;
    src_file        = sprintf(src_pat, src_dir, it0);
    fprintf('loading %s\n', src_file);
    ds              = load(src_file);
    n_t             = 1;
    n_p             = size(ds.xp{1},2);

    %% select only particles at center
    % b_ok            = ds.xp{1}(2,:) > flow.h*0.1 ...
    %                 & ds.xp{1}(3,:) > flow.h*0.1;
    b_ok            = true(1,n_p);

    %% add to gpmodel
    gpmodel.addTrainingData(ds.xp{1}(:,b_ok), ds.up{1}(:,b_ok), find(b_ok));%1:n_p);
    fprintf('[%3d / %3d] %d particles, took %0.2f s\n', ...
        n, n_timestep, length(ds.xp{1}), toc);
end

%% extract stencils, save for later in flow object
flow.Xstencil = ds.Xstencil;
flow.Vstencil = ds.Vstencil;
flow.Astencil = ds.Astencil;

%% save 
fprintf('saving to %s\n', model_file);
save(model_file, '-v7.3', ...
    'src_dir', ...
    'src_pat', ...
    'flow', ...
    'src_range', ...
    'gpmodel');
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% draw unconditional realisations of a flow field from a Gaussian process

addpath([pwd '/../../']); 
addpath([pwd '/../../../misc']); 
makepath;

%% input parameters
model_dir       = 'L:/turtle/p512_decay/';
model_pat       = '%s/downsample2x/noise1/HomogeneousGP128.mat';
n_paths         = 2500;
n_modes         = 6;

%% start parallel pool
pool            = gcp('nocreate');
if isempty(pool)
    pool        = parpool('Threads');
end
setenv('OMP_NUM_THREADS', num2str(feature('numcores')));

%% load correlation from file
model_file     = sprintf(model_pat, model_dir);
fprintf('loading twopoint correlation from %s\n', model_file);
fs              = load(model_file);
gpmodel         = fs.gpmodel;
gpmodel.kernelFactor=complex(gpmodel.kernelFactor);
clear fs;
if isa(gpmodel, 'HomogeneousGP')
    fprintf('model size %d x %d x %d\n', gpmodel.n_x);
end

%% generate grid
x1vec           = gpmodel.x1vec(1:64);
x2vec           = gpmodel.x2vec(1:64);
x3vec           = gpmodel.x3vec(1);
[x1m,x2m,x3m]   = ndgrid(x1vec, x2vec, x3vec);
x_query         = [x1m(:) x2m(:) x3m(:)].';
n_grid          = size(x1m);
n_query         = size(x_query,2);

%% sample Gaussian process on paths
fprintf('sampling process on %d paths...\n', n_paths);
u_ensemble      = zeros(3, n_query, n_paths);
for p = 1 : n_paths
    fprintf('.');
    %% generate random weights with Gaussian white noise distribution
    eta         = randn(3*prod(gpmodel.n_x), 1);
    weights     = gpmodel.toProcessWeights(eta);
    u_query     = gpmodel.designMatrixProduct(weights, x_query);
    u_ensemble(:,:,p) = u_query;
end
fprintf('\n');
% reshape
u_ensemble      = reshape(u_ensemble, [3 n_grid n_paths]);

%% do POD
fprintf('doing SVD to find modes...\n');
U_flat          = reshape(u_ensemble, [], n_paths);
sigma2          = svd(U_flat);
[U,S,V]         = svds(U_flat, n_modes);
energy_frac     = cumsum(sigma2) / sum(sigma2);
order           = 1 : n_paths;
U_modes         = reshape(U, [3 n_grid n_modes]);
U_modes         = permute(U_modes, [2 3 1 4]);
%% plot
figure(1);
clf;
plot(order, energy_frac, 'k.-');
xlabel('Mode');
ylabel('Cumulative energy fraction');

%% plot modes
figure(2);
clf;
for m = 1 : n_modes
    nexttile;
    pcolor(x1m, x2m, U_modes(:,:,3,m), 'EdgeColor', 'none');
    hold on;
    quiver(x1m, x2m, U_modes(:,:,1,m), U_modes(:,:,2,m), 'k-');
    axis equal tight xy;
    titstr=sprintf('Mode %d',m);
    title(titstr);
    colorbar;
end
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
% test the definition of the objective function for GP regression of
% turbulent channel flow
cd ..
makepath;
cd testing

%% input parameters
src_dir         = 'L:\shenfun\Re180\';
correl_pat      = '%s/%s/epoch%d/GPModel.mat';
epoch           = 5;                % training epoch
dset            = 'downsample2x/noise1/360u';
font_size       = 20;
trecon          = 50e3;%50e3:2500:60e3;   % timesteps to perform reconstructions for; if not set or empty, is loaded from model
subdomain_range = 1;%:72;             % range of datasets to process
b_cache_correlation= true;         % if available, use previously loaded correlation object

n_test          = 10000;
sigma           = 0.02; % noise variance

%% start parallel pool
pool            = gcp('nocreate');
if isempty(pool)
    pool        = parpool('Threads');
end

%% load correlation from file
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

%% details of domain
n_spline            = correlation.n_basis;
n_k2                = correlation.n_k2;
n_k3                = correlation.n_k3;
domain_lim          = correlation.domain_lim;
domain              = correlation.domain;

%% update model
fprintf('updating standard deviation...\n');
tic;
correlation.updateKernelStandardDeviation('ForceUpdate',true);
toc;

%% generate some random data to test objective function
% points are randomly distributed over measurement domain
pos                 = diag(domain) * rand(3, n_test) + domain_lim(1,:)';

% generate random weights with Gaussian white noise distribution
n_weights           = 3*n_spline*n_k2*n_k3;
normweights         = randn(n_weights, 1);
weights             = correlation.unNormaliseWeights(normweights);

%% evaluate velocity
vel                 = correlation.evaluateWeightsAt(weights, pos); % 3 x P
vel_noisy           = vel + randn([3 n_test]) * sigma;

%% find residual
fprintf('evaluating objective and gradient...\n');
[J0,grad0]          = correlation.dataObjective(pos, vel_noisy, normweights);
grad_fd             = zeros(n_weights,1);
delta               = 1e-5;
sel                 = randperm(n_weights);
sel                 = 101:105;%sel(1:5);
for i = sel
    disp(i);
    dw              = sparse(i,1,delta,n_weights,1);
    Jplus           = correlation.dataObjective(pos, vel_noisy, normweights + dw);
    Jminus          = correlation.dataObjective(pos, vel_noisy, normweights - dw);
    grad_fd(i)      = (Jplus-Jminus)/(2*delta);
end

%% compare finite difference
p=polyfit(grad_fd(sel), grad0(sel), 1);
fprintf('%f x  + %f\n',p);
figure(1);
clf;
plot(grad_fd(sel), grad0(sel), '.');

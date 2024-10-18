%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% create a reference measurement of the two-point correlation function 
addpath([pwd '/../shenfun/'])
makepath;

%% input parameters
src_dir         = 'L:\shenfun\Re180\';
if isunix
    src_dir     = '/scratch/jml1g18/tcf/Re180/';
end
input_pat       = '%s/downsample2x/t%06d/s%04d-noise0.mat';
tstep_range     = 50000 : 500 : 60000;
subdomain_range = 1:72;

correl_pat      = '%s/CFC_50000_60000_500_REF.mat';
reference_pat   = '%s/Rij_ref_500.mat';

%% load prototype
src_file        = sprintf(input_pat, src_dir, tstep_range(1), subdomain_range(1));
fs              = load(src_file);
sim_file        = sprintf('%s/%s.h5', src_dir, fs.simname);
info            = shenfun_read_parameters(sim_file);
flow            = info.flow;

% define uniform grid for x1 direction
x1vec           = linspace(fs.domain_lim(1,1), fs.domain_lim(2,1), length(fs.x1ref));
x2vec           = fs.x2ref;
x3vec           = fs.x3ref;
n_x1            = length(x1vec);
n_x2            = length(x2vec);
n_x3            = length(x3vec);
n_r2            = 2*n_x2-1;
n_r3            = 2*n_x3-1;
n_t             = length(tstep_range);
n_subdomain     = length(subdomain_range);

%% create empty structure
stats           = struct();
stats.src_dir   = src_dir;
stats.simname   = fs.simname;
stats.simsize   =  flow.N';
stats.x1vec     = x1vec;
stats.x2vec     = [-x2vec(end:-1:2), x2vec];
stats.x3vec     = [-x3vec(end:-1:2), x3vec];
stats.x1mesh    = x1vec;
stats.x2mesh    = fs.x2ref;
stats.x3mesh    = fs.x3ref;
stats.domain    = fs.domain;
stats.domain_lim= fs.domain_lim;
stats.n_x1      = length(stats.x1vec);
stats.n_x2      = length(stats.x2vec);
stats.n_x3      = length(stats.x3vec);
stats.tstep     = tstep_range;
stats.t         = flow.dt*tstep_range;
stats.dt        = flow.dt;
stats.n_t       = length(tstep_range);
stats.subdomain = subdomain_range;
stats.n_subdomain=length(subdomain_range);

% create ChannelFlowCorrelation object
stats.correlation=ChannelFlowCorrelation(stats.x1vec, stats.x2vec, stats.x3vec, x1vec(1), 0);

%% accumulate mean over input data
fprintf('Finding mean flow:\n');
ui_mean   = zeros(stats.n_x1, 3);
ui_var    = zeros(stats.n_x1, 3);
for tstep = tstep_range
    for s = subdomain_range
        %% load
        src_file    = sprintf(input_pat, src_dir, tstep, s);
        fprintf('[t=%06d, s=%02d] loading %s\n', tstep, s, src_file);
        fs          = load(src_file);
        %% interpolate
        ui          = interp1(fs.x1ref, fs.ui_ref, x1vec, 'spline', 0);
        %% 
        ui_mean = ui_mean + squeeze(mean(ui   , [2 3])) / (stats.n_t * stats.n_subdomain);
        ui_var  = ui_var  + squeeze(mean(ui.^2, [2 3])) / (stats.n_t * stats.n_subdomain);
    end
end
% finish averaging
ui_var = ui_var - ui_mean.^2;

%% accumulate correlation
fprintf('Finding two-point correlation:\n');
Rij_mean  = zeros(stats.n_x1, stats.n_x1, n_r2, n_r3, 3, 3);

for tstep = tstep_range
    for s = subdomain_range
        %% load
        tic;
        src_file    = sprintf(input_pat, src_dir, tstep, s);
        fprintf('[t=%06d, s=%02d] loading %s\n', tstep, s, src_file);
        fs          = load(src_file);

        %% interpolate and find fluctuation
        ui          = interp1(fs.x1ref, fs.ui_ref, x1vec, 'spline', 0);
        ui_prime    = ui - permute(ui_mean, [1 3 4 2]);

        %% accumulate for each slice
        uhat        = fft(fft(ui_prime, n_r2, 2), n_r3, 3);
        uhat_x1p    = reshape(uhat, [n_x1 1 n_r2 n_r3 3 1]);
        uhat_x1     = reshape(uhat, [1 n_x1 n_r2 n_r3 1 3]);
        Rij         = conj(uhat_x1p) .* uhat_x1;
        Rij         = ifft(ifft(Rij, [], 4), [], 3, 'symmetric');
        
        Rij_mean    = Rij_mean + Rij / (n_t * n_subdomain);
        toc;
    end
end
% apply shift
Rij_mean    = fftshift(fftshift(Rij_mean, 4), 3);

% correct for weight
weight_ft   = fft2(ones(n_x2, n_x3), n_r2, n_r3);
weight      = fftshift(ifft2(weight_ft.*conj(weight_ft), 'symmetric'));
Rij_mean    = Rij_mean./shiftdim(weight,-2);

%% add data to two-point correlation
tic;
stats.correlation.assign(Rij_mean, ui_mean.',1,1);
toc;

%% save to file
correl_file = sprintf(correl_pat, src_dir);
fprintf('saving correlation object to %s\n', correl_file);
save(correl_file, '-struct', 'stats', '-v7.3');
fprintf('done\n');

%% create reference object
euler       = rmfield(stats, 'correlation');
euler.ui_mean = ui_mean;
euler.ui_var  = ui_var;
euler.Rij_grid = Rij_mean;
ref_file = sprintf(reference_pat, src_dir);
fprintf('saving reference field to %s\n', ref_file);
save(ref_file, '-struct', 'euler', '-v7.3');
fprintf('done\n');

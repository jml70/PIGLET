%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
% perform Kriging reconstruction of turbulent channel flow
addpath([pwd '/../shenfun']);
addpath([pwd '/../misc']);
addpath([pwd '/../cmcl-nufft/matlab'])

%% input parameters
if isunix
    src_dir     = '/scratch/jml1g18/tcf/Re180/';
else
    src_dir     = 'L:\shenfun\Re180\';
end
simname         = 'Re180_128_192_192';
dset            = 'downsample32x';
meanflow_pat    = '%s/%s/noise0/CFC_50000_60000_100_WarmStart.mat';
correl_pat      = '%s/%s/noise0/CFC_%05d.mat';
input_pat       = '%s/%s/t%06d/s%04d-noise0.mat';
subdomain_range = 1 : 72;
tstep           = reshape(50000 : 100 : 59900, [], 10);
slurm_task_id   = getenv('SLURM_ARRAY_TASK_ID');
if ~isempty(slurm_task_id)
    slurm_task_id= str2double(slurm_task_id);
    tstep       = tstep(slurm_task_id,:);
end
if ~isempty(getenv('DATASET'))
    dset        = getenv('DATASET');
end
%tstep           = tstep(1);

u_noise_var     = 0;        % noise variance
n_downsample    = 1;        % factor by which to downsample particles

%% start parallel pool
pool            = gcp('nocreate');
if isempty(pool)
    if gpuDeviceCount() < 1
        pool    = parpool('Threads');
    else
        pool    = parpool('Threads',gpuDeviceCount());
    end
end

%% load initialised correlation object from file
meanflow_file   = sprintf(meanflow_pat, src_dir, dset);
fprintf('loading correlation object initialised with mean flow from:\n   %s\n', meanflow_file);
fs              = load(meanflow_file);
correlation     = fs.correlation;

%% iterate over timesteps
for it0 = tstep
    %% iterate over subdomains
    for s = subdomain_range
        %% load particle cloud
        t_add   = tic;
        fprintf('loading particle cloud %2d at t=%d ...\n', s, it0);
        input_file      = sprintf(input_pat, src_dir, dset, it0, s);
        ds              = load(input_file);

        %% downsample
        assert(length(ds.xp) == 2);
        n_p0            = size(ds.xp{1}, 2);
        n_p             = floor(n_p0/n_downsample);
        fprintf('   truncating %d particles down to %d particles\n', n_p0, n_p);
        ds.up           = {    (ds.xp{2}(:, 1:n_p) - ds.xp{1}(:,1:n_p))/(ds.t(2)-ds.t(1))};
        ds.xp           = {1/2*(ds.xp{2}(:, 1:n_p) + ds.xp{1}(:,1:n_p))};
    
        %% add to mean flow correlation
        fprintf('   adding training data to two point correlation...\n')
        correlation.addTrainingData(ds.xp, ds.up);
        fprintf('   took %0.3fs\n', toc(t_add));
        %%
         continue;
        %% add data with mirror image in x3=0 to enforce symmetry
        fprintf('   adding mirror image...\n');
        xp_training = diag([1 1 -1]) * ds.xp{1};
        up_training = diag([1 1 -1]) * ds.up{1};
        t_add   = tic;
        correlation.addTrainingData({xp_training}, {up_training});
        fprintf('   took %0.3fs\n', toc(t_add));
    end
end


%% save to file
correl_file = sprintf(correl_pat, src_dir, dset, tstep(1));
fprintf('saving to %s\n', correl_file);
% update details of input files
fs.src_dir      = src_dir;
fs.input_pat    = input_pat;
fs.subdomain_range=subdomain_range;
fs.tstep        = tstep;
fs.correlation  = correlation;
save(correl_file, '-struct', 'fs', '-v7.3');
fprintf('done\n');

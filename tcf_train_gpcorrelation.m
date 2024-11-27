%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
% train Gaussian process model of turbulent channel flow
% based on previous reconstructions using Gaussian process regression

addpath([pwd '/../shenfun']);
addpath([pwd '/../misc']);
makepath;

%% input parameters
if isunix
    src_dir     = '/scratch/jml1g18/tcf/Re180/';
else
    src_dir     = 'L:\shenfun\Re180\';
end
simname         = 'Re180_128_192_192';

dset            = 'downsample32x';
epoch           = 0;
b_use_reference = false;     % use reference data to train model?

correl_pat      = '%s/%s/noise0/epoch%d/CFC_%05d_%05d_%03d.mat';
input_pat       = '%s/%s/t%06d/noise0/epoch%d/s%04d.mat';
subdomain_range = 1 : 72;
tstep           = 50e3 : 500 :60e3;
slurm_task_id   = getenv('SLURM_ARRAY_TASK_ID');
if ~isempty(slurm_task_id)
    slurm_task_id= str2double(slurm_task_id);
    tstep       = tstep(slurm_task_id,:);
end
if ~isempty(getenv('DATASET'))
    dset        = getenv('DATASET');
end

%% start parallel pool
pool            = gcp('nocreate');
if isempty(pool)
    if gpuDeviceCount() < 1
        pool    = parpool('Threads');
    else
        pool    = parpool('Threads',gpuDeviceCount());
    end
end

%% load correlation object from current epoch
correl_in       = sprintf(correl_pat, ...
    src_dir, ...
    dset, ...
    epoch, ...
    tstep([1 end]), diff(tstep([1 2])));
fprintf('Epoch %d: loading correlation object %s\n', epoch, correl_in);
fs              = load(correl_in);
correlation     = fs.correlation;
correlation.resetFieldTrainingData();

%% iterate over timesteps
for it0 = tstep
    %% iterate over subdomains
    for s = subdomain_range
        %% load reconstruction
        t_add   = tic;
        fprintf('loading reconstruction %d at t=%d ...\n', s, it0);
        input_file      = sprintf(input_pat, src_dir, dset, it0, epoch, s);
        ds              = load(input_file);

        %% select data source
        if b_use_reference
            %% interpolate reference
            ui_field    = zeros([correlation.n_x,3]);
            [x1g,x2g,x3g]=ndgrid(correlation.x1vec,correlation.x2vec,correlation.x3vec);
            for c = 1 : 3
                ui_field(:,:,:,c) = interpn(ds.x1ref,ds.x2ref,ds.x3ref,ds.ui_ref(:,:,:,c),x1g,x2g,x3g,'spline',0);
            end
        else
            %% use previous reconstruction
            ui_field    = ds.ui_recon;
            assert(isequal(ds.x1vec, correlation.x1vec), 'expected grid for training data to match gaussian process model')
            assert(isequal(ds.x2vec, correlation.x2vec), 'expected grid for training data to match gaussian process model')
            assert(isequal(ds.x3vec, correlation.x3vec), 'expected grid for training data to match gaussian process model')
        end
    
        %% add to mean flow correlation
        fprintf('   adding training data to two point correlation...\n')
        correlation.addFieldTrainingData(ui_field);
        fprintf('   took %0.3fs\n', toc(t_add));
    end
end

%% save to file
% create model corresponding to the next epoch
correl_out      = sprintf(correl_pat, ...
    src_dir, ...
    dset, ...
    epoch+1, ...
    tstep([1 end]), diff(tstep([1 2])));
correl_dir      = fileparts(correl_out);
if exist(correl_dir,'dir') == 0
    mkdir(correl_dir);
end
fprintf('saving to %s\n', correl_out);
% update details of input files
fs.src_dir      = src_dir;
fs.input_pat    = input_pat;
fs.subdomain_range=subdomain_range;
fs.tstep        = tstep;
fs.correlation  = correlation;
save(correl_out, '-struct', 'fs', '-v7.3');
fprintf('done\n');

%% debug plot: show fourier coefficients
figure(100);
clf;
Phi = correlation.splinebasis(correlation.x1vec,0);
ik2 = 1;
ik3 = 1;
for i = 1 : 3
    for j = i : 3
        nexttile;
        Hij_k = squeeze(correlation.Rij_train_four(:,i,:,j,1,1));
        Rij_k = Phi * Hij_k * Phi';
        imagesc(correlation.x1vec, correlation.x1vec, abs(Rij_k)');
        axis equal tight xy;
        colorbar;
        set(gca,'fontsize',20,'ticklabelinterpreter','latex');
        xlabel('$x_1/h$','interpreter','latex');
        ylabel('$x_1''/h$','interpreter','latex');
        titstr=sprintf('$R_{%d%d}, k_2=%0.1f, k_3=%0.1f$', i,j,correlation.k2vec(ik2),correlation.k3vec(ik3));
        title(titstr,'interpreter','latex');
    end
end

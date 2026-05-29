%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% using particle tracking data from homomgeneous, isotropic turbulence
% reconstruct and quantify uncertainty in flow fields with Gaussian process
% regression
% 
addpath([pwd '/../../']); 
addpath([pwd '/../../../misc']); 
makepath;

%% input parameters
% Paths to data
if isunix
    src_dir     = '/scratch/jml1g18/hit/';
else
    src_dir     = 'L:/turtle/p512_decay/';
end
input_pat       = '%s/bigbox%dx/t%06d/s%04d-%s.mat';
correl_pat      = '%s/bigbox%dx/%s/HomogeneousGP128.mat';
initial_pat     = '%s/bigbox%dx/t%06d/%s/s%04d-linear0ic-%d.mat';
recon_pat       = '%s/bigbox%dx/t%06d/%s/s%04d-linear0ic-%d.mat';
% What data to process
noiselevel      = 'noise1';
n_downsample    = 32;       % factor by which to downsample particles
t_range         = 16416;    % timesteps to perform reconstructions for
sample_range    = 1;%1:64;

if ispc
    n_threads_per_process = 20;       % number of threads/process for parfor
else
    n_threads_per_process = 3;
end

% Algorithm options
b_use_acceleration=0;       % use acceleration information?
checkoutput     = false;    % check output exists before processing
uncertainty     = false;    % evaluate GPR uncertainty
algorithm       = 'MAP';    %  Exact, MAP, PoE, Kalman
font_size       = 20;       % font size for plots

% PoE specific options
partition_method='random'; % method for partitioning input into experts
poe_expert_size = 2000;     % max number of particles for PoE experts
normalised      = false;    % if true, process weights are normalised
fourier_weights = false;    % if true, apply PoE to Fourier weights

% Ensemble generation options
ensemble_size   = 30;       % ensemble size. if empty, use model default
ensemble_uncertainty=true;  % generate uncertainty from ensemble?
ensemble_weights= false;    % save weights from ensemble?

% MAP algorithm specific options
b_use_initial_condition=1;  % load initial condition from previous calculation?
n_p_first_guess = 1;      % maximum number of particles to use in initial guess
%n_max_iter      = 1000;       % maximum number of iterations for MAP estimate
lbfgs_modes     = 5;        % number of vectors to use with lbfgs

slurm_task_id       = getenv('SLURM_ARRAY_TASK_ID');
if ~isempty(slurm_task_id)
    fprintf('slurm task id = "%s"\n', slurm_task_id);
    slurm_task_id   = str2double(slurm_task_id);
    slurm_chunk_size= 1;
    if ~isempty(getenv('SLURM_ARRAY_CHUNK_SIZE'))
        slurm_chunk_size= str2double(getenv('SLURM_ARRAY_CHUNK_SIZE'));
    end
    sample_range = reshape(sample_range, [], slurm_chunk_size);
    sample_range = sample_range(slurm_task_id,:);
else
    %sample_range = sample_range(1);
end
if ~isempty(getenv('DOWNSAMPLE'))
    n_downsample = str2double(getenv('DOWNSAMPLE'));
end
if ~isempty(getenv('NOISE'))
    noiselevel   = getenv('NOISE');
end

%% start parallel pool
pool            = gcp('nocreate');
if isempty(pool) 
    n_cores     = feature('numcores');
    n_workers   = floor(n_cores / n_threads_per_process);
    %pool        = parpool('Processes', n_workers);
    maxNumCompThreads(n_threads_per_process);
end
setenv('OMP_NUM_THREADS', num2str(maxNumCompThreads));

%% load correlation from file
model_file     = sprintf(correl_pat, src_dir, n_downsample, noiselevel);
fprintf('loading twopoint correlation from %s\n', model_file);
fs              = load(model_file);
gpmodel         = fs.gpmodel;
warning('fixing viscosity');
gpmodel.nu      = 1.0480e-3;
warning('fixing acceleration noise variance')
gpmodel.accNoiseVariance = gpmodel.noiseVariance * 2.3666e+04;
if fourier_weights
    gpmodel.weightFormat = 2;
else
    gpmodel.weightFormat = 1;
end

clear fs;
if isa(gpmodel, 'HomogeneousGP')
    fprintf('model size %d x %d x %d\n', gpmodel.n_x);
end

%% iterate over timestep and subdomain
for tstep = t_range
    %% iterate over subdomains
    for s = sample_range(:)'
        maxNumCompThreads(n_threads_per_process);
        %% check output
        recon_file      = sprintf(recon_pat, src_dir, n_downsample, t_range, noiselevel, s, iter0+n_max_iter);
        if checkoutput && exist(recon_file, 'file') ~= 0
            warning('output %s already exists, skipping', recon_file);
            continue;
        end

        %% load input
        input_file      = sprintf(input_pat, src_dir, n_downsample, tstep, s, noiselevel);
        fprintf('t=%6d, s=%3d\n', tstep, s);
        fprintf('   loading particle cloud: %s\n', input_file);
        ds              = load(input_file);
        n_t             = length(ds.t);

        %% get trajectory
        pos                 = ds.xp{1};
        vel                 = ds.up{1};
        if b_use_acceleration
            acc             = ds.ap{1};
        else
            acc             = [];
        end

        %% define grid for reconstruction
        % use grid defined by reference
        ds.x1vec        = ds.x1ref;
        ds.x2vec        = ds.x2ref;
        ds.x3vec        = ds.x3ref;
        [x1m,x2m,x3m]   = ndgrid(ds.x1vec, ds.x2vec, ds.x3vec);
        n_grid          = size(x1m);
        xquery          = [x1m(:) x2m(:) x3m(:)].';

        %% reconstruct
        fprintf('   GPR reconstruction:\n');
        ds.model_file   = model_file;
        ds.t_recon      = ds.t;
        ds.gpmodel.noiseVariance    = gpmodel.noiseVariance;
        ds.gpmodel.accNoiseVariance = gpmodel.accNoiseVariance;
        t_interp        = tic;
        if strcmpi(algorithm, 'MAP')
            %% optionally, load initial condition
            weights0 = [];
            if b_use_initial_condition
                icfile   = sprintf(initial_pat, src_dir, n_downsample, tstep, noiselevel, s, iter0);
                fprintf('loading initial condition from %s\n', icfile);
                try
                    ic       = load(icfile);
                    weights0 = ic.weights;
                catch
                    warning('failed to load initial condition');
                end
            end
            recon           = gpmodel.predict(...
                xquery, ...
                pos, vel, acc, ...
                algorithm, ...
                'Pmax', n_p_first_guess, ...
                'm', lbfgs_modes, ...
                'MaxIterations', n_max_iter, ...
                'InitialCondition', weights0);
        else
            recon           = gpmodel.predict(...
                xquery, ...
                pos, vel, acc, ...
                algorithm, ...
                'PartitionMethod', partition_method, ...
                'Normalised', normalised, ...
                'MaxInputSize', poe_expert_size, ...
                'Ensemble', ensemble_uncertainty, ...
                'EnsembleUncertainty', ensemble_uncertainty, ...
                'EnsembleSize', ensemble_size, ...
                'Uncertainty', uncertainty);
        end

        ds.ui_recon     = permute(reshape(recon.velocity   , [3 n_grid]), [2 3 4 1]);
        ds.ui_uncertainty=permute(reshape(recon.uncertainty, [3 n_grid]), [2 3 4 1]);
        if recon.options.Ensemble
            ds.ui_ensemble=reshape(recon.ensemble.output, 3, n_grid(1), n_grid(2), n_grid(3), []);
            ds.ui_ensemble=permute(ds.ui_ensemble, [2 3 4 1 5]);% nx,ny,nz,3,T
        else
            ds.ui_ensemble=ds.ui_recon;
        end
        fprintf('   reconstruction took %0.1f s\n', toc(t_interp));

        %% solve for extras
        fprintf('   solving for velocity on tracers...\n');
        if isvector(recon.ensemble.meanWeights)
            ds.weights  = gpmodel.toTensorWeights(recon.ensemble.meanWeights, 'Normalised', false);
        else
            ds.weights  = recon.ensemble.meanWeights;
        end
        ds.up_recon     = gpmodel.designMatrixProduct(ds.weights, pos);
        fprintf('   solving for acceleration field...\n');
        ds.a_recon      = gpmodel.acceleration(xquery, ds.weights);
        ds.a_recon      = permute(reshape(ds.a_recon ,[3 n_grid]), [2 3 4 1]);   
        % solve for acceleration on particles
        ds.ap_recon     = gpmodel.acceleration(pos, ds.weights);
        fprintf('   solving for pressure field...\n')
        ds.p_recon      = 1000*gpmodel.pressure(ds.weights, xquery);
        ds.p_recon      = reshape(ds.p_recon, n_grid);

        % get rid of weights
        if strcmpi(algorithm, 'MAP') == false
            ds          = rmfield(ds, 'weights');
        end
        
        %% save reconstruction to file
        fprintf('   saving reconstruction to %s\n', recon_file);
        recon_dir       = fileparts(recon_file);
        if exist(recon_dir, 'dir') == 0
            mkdir(recon_dir);
        end
        save(recon_file, '-fromstruct', ds, '-v7.3');
    end
end

%% interpolate reference on reconstruction grid
ui_recon=ds.ui_recon;
xp_sel=ds.xp{1};
up_sel=ds.up{1};
x1vec=ds.x1vec;
x2vec=ds.x2vec;
x3vec=ds.x3vec;
[x1m,x2m,x3m]   = ndgrid(x1vec, x2vec, x3vec);
ui_ref = zeros(size(ui_recon));
for c=1:3
    ui_ref(:,:,:,c) = interpn(ds.x1ref, ds.x2ref, ds.x3ref, ds.ui_ref(:,:,:,c), x1m, x2m, x3m, 'spline');
end
ui_error = ui_recon-ui_ref;
ui_error_profile=squeeze(sqrt(var(ui_error,[],[2 3])));
ui_error_rms = sqrt(squeeze(mean(ui_error.^2, [1 2 3])));
fprintf('RMS error: %g %g %g\n', ui_error_rms);

%% check on divergence
if strcmpi(algorithm, 'PoE')
    u_four = gpmodel.toTensorWeights(recon.ensemble.meanWeights,'Normalised',false);
    vgt = gpmodel.vgt(u_four,xquery);
    fprintf('after using product of experts, rms div is = %g\n', ...
        rms(ndtrace(vgt)) );
end

%% 
if isunix
    return;
end

%% display reconstruction in 3D
figure(1);
clf;
scale=0.05;
plot3(xp_sel(1,:), xp_sel(2,:), xp_sel(3,:), 'ko', 'markerfacecolor', 'k', 'markersize', 4);
hold on;
% quiver3sc(xp_sel(1,:), xp_sel(2,:), xp_sel(3,:), ...
%     up_sel(1,:), up_sel(2,:), up_sel(3,:), scale, 'k-');

quiver3(xp_sel(1,:), xp_sel(2,:), xp_sel(3,:), ...
     up_sel(1,:), up_sel(2,:), up_sel(3,:), 'k-');

c = 1;
h_slice = slicen(x1vec, x2vec, x3vec, ui_recon(:,:,:,c), x1vec([1 end]), x2vec(end), x3vec(end));
set(h_slice, 'EdgeColor', 'k', 'FaceColor', 'interp');

axis equal xy;
xlim(x1vec([1 end]));
ylim(x2vec([1 end]));
zlim(x3vec([1 end]));
view(30,-60);
camup([1 0 0]);
box on;
xlabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$x/h$', 'interpreter', 'latex', 'fontsize', font_size);
zlabel('$z/h$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
cb=colorbar;
caxis([-1 1]*3);
colormap(redblue);
title(cb,'$v/U_b$', 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);

%% display slice in 2D
figure(2);
clf;
c = 2;
ix3=32;%find(x3vec==0);
scale=3;
eta_ref=ds.flow.eta;
bg = ui_error(:,:,ix3,c)/ds.flow.u_prime;

% background
h = pcolor(x2vec/eta_ref, x1vec/eta_ref, bg);
set(h,'edgecolor', 'none', 'FaceColor', 'interp');
hold on;
% reconstructed vectors
rx=1:2:length(x1vec);
ry=1:2:length(x2vec);
% reference vectors
%quiversc(x2m(rx,ry,ix3)/eta_ref, x1m(rx,ry,ix3)/eta_ref, ui_ref(rx,ry,ix3,2), ui_ref(rx,ry,ix3,1), scale, 'k-', 'color', [1 1 1]*.5);
%quiversc(x2m(rx,ry,ix3)/eta_ref, x1m(rx,ry,ix3)/eta_ref, ui_recon(rx,ry,ix3,2), ui_recon(rx,ry,ix3,1), scale, 'k-');
quiver(x2m(rx,ry,ix3)/eta_ref, x1m(rx,ry,ix3)/eta_ref, ui_ref(rx,ry,ix3,2), ui_ref(rx,ry,ix3,1), scale, 'k-', 'color', [1 1 1]*.5);
quiver(x2m(rx,ry,ix3)/eta_ref, x1m(rx,ry,ix3)/eta_ref, ui_recon(rx,ry,ix3,2), ui_recon(rx,ry,ix3,1), scale, 'k-');

% data points
dx3=mean(diff(x3vec));
r=abs(xp_sel(3,:) - x3vec(ix3)) < dx3;
plot(xp_sel(2,r)/eta_ref, xp_sel(1,r)/eta_ref, 'ko', 'markerfacecolor', 'k', 'markersize', 8);
%quiversc(xp_sel(2,:), xp_sel(1,:), up_sel(2,:), up_sel(1,:), scale, 'r');

axis equal tight xy;
cb=colorbar;
cmap=flip(brewermap(64,'RdBu'));
colormap(cmap);
caxis([-1 1]*0.3);
xlim(x2vec([1 end])/eta_ref);
ylim(x1vec([1 end])/eta_ref);
title(cb,'$\Delta u/u''$', 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
set(gca,'xtick',0:20:100,'ytick',0:20:100);
ylabel('$x_2/\eta$', 'interpreter', 'latex', 'fontsize', font_size);
xlabel('$x_1/\eta$', 'interpreter', 'latex', 'fontsize', font_size);
title('Reconstruction Error', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);

%% plot error profile
figure(3);
clf;
plot(x1vec, ui_error_profile, '-');
set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
xlabel('$y/h$','interpreter','latex','fontsize',font_size);
ylabel('RMS error $\langle\Delta u^2\rangle^{1/2}$','interpreter','latex','fontsize',font_size);
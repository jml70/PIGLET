%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
% perform Kriging reconstruction of case 1 from data assimilation challenge
addpath([pwd '/../../../misc']);
addpath([pwd '/../../']);
makepath;

%% input parameters
if isunix
    src_dir     = '/scratch/jml1g18/DAChallenge/DA_CASE01/';
else
    src_dir     = 'L:\DAChallenge\DA_CASE01\';
end
%dset            = 'DA_CASE01_FP/DA_CASE01_FP_ppp_0_001/CV10-FP/';
input_pat       = '%s/%s/s%04d.mat';
recon_pat       = '%s/%s/s%04d-mirror128.mat';
initial_pat     = '%s/%s/s%04d-mirror128.mat';
model_pat       = '%s/%s/../../models/MirrorGP128.mat';
tstep_range     = 0;%0:48;

font_size       = 20;

b_mirror        = 0;    % use particle mirroring to apply BC? makes it worse...
b_apply_bc      = 1;    % apply no slip boundary condition?
n_bc_skip       = 4;    % skip every nth vector in applying bc

checkoutput     = false;    % check output exists before processing
uncertainty     = false;    % evaluate GPR uncertainty
ensemble_uncertainty=false; % evaluate uncertainty from ensemble
ensemble_size   = 1e3;      % if empty, use model default
b_use_acceleration=0;       % use acceleration information?
b_use_initial   = 0;        % use initial condition loaded from file

method          = 1;        % 0 = exact GP, 1 = MAP estimate, 2 = MAP estimate with PCG, 3 = linear interpolation
n_p_first_guess = 11e3;     % maximum number of particles to use in initial guess
n_max_iter      = 300;      % maximum number of iterations for MLE

%% load slurm vars for cluster
slurm_task_id   = str2double(getenv('SLURM_ARRAY_TASK_ID'));
slurm_n_tasks   = str2double(getenv('SLURM_ARRAY_N_TASKS'));
if ~isempty(getenv('DATASET'))
    dset        = getenv('DATASET');
end

if ~isnan(slurm_n_tasks) && ~isnan(slurm_task_id)
    n_per_task  = ceil(length(tstep_range) / slurm_n_tasks);
    task0       = (slurm_task_id-1)*n_per_task + 1;
    task1       = min(task0 + n_per_task - 1, length(tstep_range));
    tstep_range = tstep_range(1,task0:task1);

    fprintf('SLURM job %d of %d\n', slurm_task_id, slurm_n_tasks);
    fprintf('dataset: %s\n', dset);
    disp(tstep_range);
end

%% load correlation from file
model_file      = sprintf(model_pat, src_dir, dset);
fprintf('loading twopoint correlation from %s\n', model_file);
fs              = load(model_file);
gpmodel         = fs.gpmodel;
gpmodel.nu      = 1e-6;
fs.flow.U_bulk  = 0.2;
flow            = fs.flow;
% specify mean body force
gpmodel.meanBodyForce = [1;0;0] * 2*flow.u_tau^2/flow.h;
clear fs;

if isa(gpmodel, 'HomogeneousGP')
    fprintf('model size %d x %d x %d\n', gpmodel.n_x);
    % cast kernelFactor to complex
    % this accelerates calls to pagemtimes, which are 10x slower when
    % kernelFactor is real-valued
    gpmodel.kernelFactor = complex(gpmodel.kernelFactor); 
end
if isa(gpmodel, 'IsotropicGP')
    b_mle       = false;
    warning('isotropic model must use exact Gaussian process');
end

%% iterate over timestep
for tstep = tstep_range
    %% check output
    recon_file      = sprintf(recon_pat, src_dir, dset, tstep);
    if checkoutput && exist(recon_file, 'file') ~= 0
        warning('output %s already exists, skipping', recon_file);
        continue;
    end

    %% load input
    input_file      = sprintf(input_pat, src_dir, dset, tstep);
    fprintf('t=%4d\n', tstep);
    fprintf('   loading particle cloud: %s\n', input_file);
    ds              = load(input_file);
    fprintf('   result will be saved to %s\n', recon_file);
    n_t             = 1;
    ds.model_file   = model_file;
    flow            = ds.flow;
    ds.flow.U_bulk  = 0.2;% fix bug
    ap0             = ds.ap;
    if ~b_use_acceleration
        ds.ap       = {zeros(3,0)};
    end

    %% define grid for reconstruction
    % use grid defined by reference
    [x1m,x2m,x3m]   = ndgrid(ds.x1vec, ds.x2vec, ds.x3vec);
    n_grid          = size(x1m);
    xquery          = [x1m(:) x2m(:) x3m(:)].';

    %% apply mirroring condition
    if b_mirror
        % original particles in bottom left of y-z plane
        xp_BL       = ds.xp{1};
        up_BL       = ds.up{1};
        ap_BL       = ds.ap{1};
        % mirror image in y=h plane 
        xp_BR       = diag([1 -1  1]) * xp_BL + [0; 2*flow.h; 0]; % mirror in x2 = h
        up_BR       = diag([1 -1  1]) * up_BL;
        ap_BR       = diag([1 -1  1]) * ap_BL;
        % mirror image in z=h plane
        xp_TL       = diag([1  1 -1]) * xp_BL + [0; 0; 2*flow.h]; % mirror in x3 = h
        up_TL       = diag([1  1 -1]) * up_BL;
        ap_TL       = diag([1  1 -1]) * ap_BL;
        % mirror in both y=h and z=h plane
        xp_TR       = diag([1 -1 -1]) * xp_BL + [0; 2*flow.h; 2*flow.h]; % mirror in x3 = h and x2=h
        up_TR       = diag([1 -1 -1]) * up_BL;
        ap_TR       = diag([1 -1 -1]) * ap_BL;
        % combine mirror images
        ds.xp{1}    = cat(2, xp_BL, xp_BR, xp_TL, xp_TR);
        ds.up{1}    = cat(2, up_BL, up_BR, up_TL, up_TR);
        ds.ap{1}    = cat(2, ap_BL, ap_BR, ap_TL, ap_TR);
        fprintf('   applying mirror symmetry raised particle count to %d\n', size(ds.xp{1},2));
    end

    %% apply boundary condition
    % generate pseudo-data which encode the no-slip boundary condition at
    % y=0 and z=0
    if b_apply_bc
        % y = 0 boundary condition
        [x1bc_y0,x2bc_y0,x3bc_y0] = ndgrid(gpmodel.x1vec(1:n_bc_skip:end), 0, gpmodel.x3vec(1:n_bc_skip:end));
        % z = 0 boundary condition
        [x1bc_z0,x2bc_z0,x3bc_z0] = ndgrid(gpmodel.x1vec(1:n_bc_skip:end), gpmodel.x2vec(1:n_bc_skip:end), 0);
        % create pseudo-data encoding boundary condition
        x_bc        = [x1bc_y0(:) x2bc_y0(:) x3bc_y0(:); x1bc_z0(:) x2bc_z0(:) x3bc_z0(:)].';
        U_bc        = zeros(size(x_bc));
        a_bc        = zeros(size(x_bc));
        n_bc        = size(x_bc,2);
        % add to observation
        ds.xp{1}    = cat(2, ds.xp{1}, x_bc);
        ds.up{1}    = cat(2, ds.up{1}, U_bc);
        if b_use_acceleration
            ds.ap{1}= cat(2, ds.ap{1}, a_bc);
        end
        fprintf('   added %d points representing no-slip boundary condition\n', n_bc);
    end

    %% reconstruct
    fprintf('   GPR reconstruction:\n');
    % store parameters
    ds.model_file   = model_file;
    ds.t_recon      = ds.tstep0;
    ds.method       = method;
    ds.n_p_first_guess=n_p_first_guess;
    ds.n_max_iter   = n_max_iter;
    ds.b_apply_bc   = b_apply_bc;
    ds.n_bc_skip    = n_bc_skip;
    t_interp        = tic;
    switch(method)
        case 0 % exact Gaussian process
            recon       = gpmodel.predict(...
                xquery, ...
                ds.xp{1}, ds.up{1}, ds.ap{1}, ...
                'EnsembleUncertainty', ensemble_uncertainty, ...
                'EnsembleSize', ensemble_size, ...
                'Uncertainty', uncertainty);
            ds.weights      = recon.ensemble.meanWeights;
        case 1 % Maximum a posteriori estimate
            % use approximate gradient descent algorithm to solve for
            % maximum likelihood estimate of flow field
            if b_use_initial
                initial_file= sprintf(initial_pat, src_dir, dset, tstep);
                fprintf('   using initial condition from %s\n', initial_file);
                ic      = load(initial_file);
                weights0= ic.weights;
            else
                weights0= [];
            end

            recon       = gpmodel.predictMLE(...
                xquery, ...
                ds.xp{1}, ds.up{1}, ds.ap{1}, ...
                'Pmax', n_p_first_guess, ...
                'MaxIterations', n_max_iter,...
                'Algorithm', 'quasi-newton', ...
                'InitialCondition', weights0);
             ds.weights      = recon.ensemble.meanWeights;
             ds.pos0 = recon.pos0; % positions used for initial MAP estimate
        case 2 % MAP using PCG method
            recon       = gpmodel.predictPCG(...
                xquery, ...
                ds.xp{1}, ds.up{1}, ds.ap{1}, ...
                'MaxIterations', n_max_iter, ...
                'Algorithm', 'quasi-newton');
            ds.weights      = recon.ensemble.meanWeights;
        case 3 % linear interpolation
            recon       = gpmodel.interplin(xquery, ds.xp{1}, ds.up{1});
            recon.options.EnsembleUncertainty=false;
    end

    %% store in structure
    ds.ap = ap0; % put acceleration back to what it was to begin with
    ds.ui_recon     = permute(reshape(recon.velocity   , [3   n_grid]), [2 3 4 1]);
    ds.ui_uncertainty=permute(reshape(recon.uncertainty, [3   n_grid]), [2 3 4 1]);
    if recon.options.EnsembleUncertainty
        ds.ui_ensemble=reshape(recon.ensemble.output, 3, n_grid(1), n_grid(2), n_grid(3), []);
        ds.ui_ensemble=permute(ds.ui_ensemble, [2 3 4 1 5]);% nx,ny,nz,3,T
    else
        ds.ui_ensemble=ds.ui_recon;
    end
    fprintf('   reconstruction took %0.1f s\n', toc(t_interp));

    %% solve for vgt, pressure and acceleration
    if method <= 2
        fprintf('   solving for velocity on tracers...\n');
        ds.up_recon     = gpmodel.designMatrixProduct(ds.weights, ds.xp{1});
        fprintf('   solving for velocity gradient...\n')
        ds.vgt          = gpmodel.vgt(ds.weights, xquery);
        ds.vgt          = permute(reshape(ds.vgt, [3 3 n_grid]), [3 4 5 1 2]);
        fprintf('   solving for acceleration field...\n');
        ds.a_recon      = gpmodel.acceleration(xquery, ds.weights);
        ds.a_recon      = permute(reshape(ds.a_recon ,[3 n_grid]), [2 3 4 1]);   
        % solve for acceleration on particles
        ds.ap_recon     = gpmodel.acceleration(ds.xp{1}, ds.weights);
        fprintf('   solving for pressure field...\n')
        ds.p_recon      = 1000*gpmodel.pressure(ds.weights, xquery);
        ds.p_recon      = reshape(ds.p_recon, n_grid);
    else
        ds.vgt          = nan([n_grid,3,3]);
        ds.a_recon      = nan([n_grid,3]);
        ds.p_recon      = nan(n_grid);
        ds.up_recon     = nan([3 size(xquery,2)]);
        ds.ap_recon     = nan([3 size(xquery,2)]);
    end
    
    %% save reconstruction to file
    fprintf('   saving reconstruction to %s\n', recon_file);
    recon_dir       = fileparts(recon_file);
    if exist(recon_dir, 'dir') == 0
        mkdir(recon_dir);
    end
    save(recon_file, '-struct', 'ds', '-v7.3');
end

%% 
if isunix
    return;
end

%% cross-validation with reserved data points
xp_cv       = ds.xp_ref{1};
up_cv       = ds.up_ref{1};
n_cv        = size(xp_cv,2);
x1vec       = ds.x1vec;
x2vec       = ds.x2vec;
x3vec       = ds.x3vec;
up_interp   = zeros(size(xp_cv));
for c=1:3
    up_interp(c,:) = interpn(ds.x1vec, ds.x2vec, ds.x3vec, ...
        ds.ui_recon(:,:,:,c), ...
        xp_cv(1,:), xp_cv(2,:), xp_cv(3,:), 'spline');
end
ui_error    = up_interp - up_cv;
ui_error_rms= sqrt(mean(ui_error.^2, 2));
fprintf('cross-validation with %d points\n', n_cv);
fprintf('RMS error: %6.3f %6.3f %6.3f m/s\n', ui_error_rms);
fprintf('         : %6.3f %6.3f %6.3f U_bulk\n', ui_error_rms/flow.U_bulk);
fprintf('         : %6.3f %6.3f %6.3f sigma\n', ui_error_rms/gpmodel.noiseVariance.^0.5);

%% display reconstruction in 3D
figure(1);
clf;
showvec   = 0;
showslice = 1;

if showvec
    % cross-validation data points
    scale=0.02;
    plot3(xp_cv(1,:), xp_cv(2,:), xp_cv(3,:), 'ko', 'markerfacecolor', 'k', 'markersize', 4);
    hold on;
    % cross-validation as reference
    quiver3sc(xp_cv(1,:), xp_cv(2,:), xp_cv(3,:), ...
        up_cv(1,:), up_cv(2,:), up_cv(3,:), scale, 'k-');
    % reconstructed velocity
    quiver3sc(xp_cv(1,:), xp_cv(2,:), xp_cv(3,:), ...
        up_interp(1,:), up_interp(2,:), up_interp(3,:), scale, 'b-');
end

if showslice
    c = 1;
    rx= [1 50 101];
    ry= [100];
    rz= [100];
    h_slice = slicen(ds.x1vec, ds.x2vec, ds.x3vec, ...
        ds.ui_recon(:,:,:,c), ...
        ds.x1vec(rx), ds.x2vec(ry), ds.x3vec(rz));
    set(h_slice, 'EdgeColor', 'none', 'FaceColor', 'interp');
end

axis equal xy;
xlim(ds.x1vec([1 end]));
ylim(ds.x2vec([1 end]));
zlim(ds.x3vec([1 end]));
view(30,-60);
camup([1 0 0]);
box on;
xlabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$x/h$', 'interpreter', 'latex', 'fontsize', font_size);
zlabel('$z/h$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
cb=colorbar;
colormap(parula);
title(cb,'$v/U_b$', 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);

%% display slice in 2D
figure(2);
clf;
c   = 1;
ix1 = 50;
ix3 = 50;%find(x3vec==0);
scale=2;
bg   = squeeze(ds.ui_recon(ix1,:,:,c));

% background
h = pcolor(ds.x2vec/flow.h, ds.x3vec/flow.h, bg');
set(h,'edgecolor', 'none', 'FaceColor', 'interp');
hold on;
% reconstructed vectors
rx=1:2:length(x1vec);
ry=1:2:length(x2vec);
rz=1:2:length(x3vec);
quiversc(x2m(ix1,ry,rz)/flow.h, ...
    x3m(ix1,ry,rz)/flow.h, ...
    ds.ui_recon(ix1,ry,rz,2), ...
    ds.ui_recon(ix1,ry,rz,3), scale, 'k-');

axis equal tight xy;
cb=colorbar;
colormap(parula);
xlim([0 1]);
ylim([0 1]);
title(cb,'$u/U_b$', 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);

xlabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$z/h$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);

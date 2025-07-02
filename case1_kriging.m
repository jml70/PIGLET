%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
% perform Kriging reconstruction of case 1 from data assimilation challenge
addpath([pwd '/../misc']);
makepath;

%% input parameters
if isunix
    src_dir     = '/scratch/jml1g18/DAChallenge/DA_CASE01/';
else
    src_dir     = 'L:\DAChallenge\DA_CASE01\';
end
dset            = 'DA_CASE01_TR/DA_CASE01_TR_ppp_0_001';
input_pat       = '%s/%s/s%04d-cv10.mat';
recon_pat       = '%s/%s/s%04d-cv10-approx.mat';
correl_pat      = '%s/%s/../../DA_CASE01_TR/DA_CASE01_TR_ppp_0_050/GPModel.mat';

font_size       = 20;

n_max_iter      = 10;       % max iterations for approximate solver
approximate     = true;     % use approximate algorithm?
checkoutput     = false;     % check output exists before processing
uncertainty     = false;    % evaluate kriging uncertainty
tstep_range     = 0;%0:48;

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

%% start parallel pool
pool            = gcp('nocreate');
if isempty(pool)
    pool        = parpool('Threads');
end

%% load correlation from file
correl_file     = sprintf(correl_pat, src_dir, dset);
fprintf('loading twopoint correlation from %s\n', correl_file);
fs              = load(correl_file);
correlation     = fs.correlation;
clear fs;

%% build DFT model          
if approximate
    correlation.buildDFT();
end

%% iterate over timestep and subdomain
for tstep = tstep_range
    %% load input
    input_file      = sprintf(input_pat, src_dir, dset, tstep);
    fprintf('t=%4d\n', tstep);
    fprintf('   loading particle cloud: %s\n', input_file);
    ds              = load(input_file);
    n_t             = 1;
    ds.correl_file  = correl_file;
    ds.ap           = {};
    flow            = ds.flow;

    %% define grid for reconstruction
    [x1m,x2m,x3m]   = ndgrid(ds.x1vec, ds.x2vec, ds.x3vec);
    n_grid          = size(x1m);
    ximat           = [x1m(:) x2m(:) x3m(:)].';

    %% reconstruct
    pos             = {[ds.xp{1}, ds.x_bc]};
    vel             = {[ds.uprime{1}, ds.u_bc]};                        
    acc             = {};

    fprintf('   kriging reconstruction:\n');
    t_interp        = tic;
    if approximate
        recon       = correlation.interpolateDFT(ximat, pos{1}, vel{1}, ...
            'max_iter', n_max_iter);
    else
        recon       = correlation.interpolate(ximat, pos, vel, acc, 1, 1, 'Uncertainty', uncertainty);
    end
    ds.ui_recon     = permute(reshape(recon.velocity   , [3 n_grid]), [2 3 4 1]);
    ds.ui_uncertainty= permute(reshape(recon.uncertainty, [3 n_grid]), [2 3 4 1]);
    fprintf('   reconstruction took %0.1f s\n', toc(t_interp));
    
    %% interpolate mean flow from reference
    fprintf('   rms fluctuation: %6.5f %6.5f %6.5f m/s\n', rms(ds.ui_recon,1:3))
    % add mean flow back
    Ui_mean             = zeros(size(ds.ui_recon));
    [x2ref,x3ref]       = ndgrid(ds.x2ref, ds.x3ref);
    for i = 1 : 3
        Ui_mean(:,:,:,i)= interpn(x2ref, x3ref, ds.Uref(:,:,i), x2m, x3m, 'spline', 0);
    end
    ds.ui_recon         = Ui_mean + ds.ui_recon;
    
    %% save reconstruction to file
    recon_file      = sprintf(recon_pat, src_dir, dset, tstep);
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
fprintf('         : %6.3f %6.3f %6.3f sigma\n', ui_error_rms/correlation.noiseVariance.^0.5);

%% display reconstruction in 3D
figure(1);
clf;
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


c = 1;
rx= [1 50 101];
ry= [100];
rz= [100];
h_slice = slicen(ds.x1vec, ds.x2vec, ds.x3vec, ...
    ds.ui_recon(:,:,:,c), ...
    ds.x1vec(rx), ds.x2vec(ry), ds.x3vec(rz));
set(h_slice, 'EdgeColor', 'none', 'FaceColor', 'interp');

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
scale=2.5;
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

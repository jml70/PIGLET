%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% train mean flow and guess initial condition for HomogeneousGP model

addpath([pwd '/../../']);
makepath;

%% input parameters
src_dir             = 'L:\DAChallenge\DA_CASE01_12092025\DA_CASE01_TR\';
if isunix
    src_dir         = '/scratch/jml1g18/DAChallenge/DA_CASE01_12092025/DA_CASE01_TR/';
end
src_dset            = 'DA_CASE01_TR_ppp_0_010/CV10-SP/';
src_pat             = '%s/%s/s%04d.mat';
src_range           = 0 : 49;% [4 : 4 : 49, 50 : 99];
model_pat           = '%s/%s/epoch0/HomogeneousGP.mat';

font_size           = 24;
n_grid_x            = 32;
sigma_rbf           = 2*0.1/32;% 6*0.1/128; % length-scale for Gaussian RBF 
n_max_iter          = 200;

% obtained from rms residual of spline filtering
u_noise_var         = [1.92e-7; 1.92e-7; 6.31e-7];
a_noise_var         = [4.60e-3; 4.60e-3; 15.1e-3];

%% load reference mean flow from file
mean_file           = 'plotyz_Retau1000.dat';
[Vmean, flow]       = case1_loadmean(mean_file);
% Taylor microscale estimate
Vmean.k             = 1/2 * Vmean.uu(:,:,1,1) + Vmean.uu(:,:,2,2) + Vmean.uu(:,:,3,3); % TKE
flow.tke            = trapz(Vmean.y, trapz(Vmean.z, Vmean.k, 2), 1)/(2*flow.h)^2; % average TKE
flow.lambda_f       = sqrt(15 * flow.nu * (flow.tke/3*2) / flow.epsilon);
% integral lengthscale estimate based on dissipation rate
C_epsilon           = 0.4; % high Re asymptote
flow.L_int          = C_epsilon * sqrt(flow.tke/3*2)^3 / flow.epsilon;

%% create minimal homogeneous GP model
n_grid              = [1 2 2] * n_grid_x;
dx                  = [2 4 4] * flow.h ./ n_grid;
domainSize          = n_grid .* dx;
% create uniform grid 
x1vec               = (0 : n_grid(1)-1) * dx(1);
x2vec               = (0 : n_grid(2)-1) * dx(2);
x3vec               = (0 : n_grid(3)-1) * dx(3);
fprintf('creating HomogeneousGP model on %4d x %4d x %4d grid\n', n_grid);
fprintf('domain size is                  %0.2f x %0.3f x %0.2f m\n', domainSize)
gpmodel             = HomogeneousGP(x1vec, x2vec, x3vec);

%% define no-slip boundary condition points
% boundary on y = 0
[x1bc,x2bc,x3bc]    = ndgrid(x1vec, 0, x3vec);
pos_bc              = [x1bc(:) x2bc(:) x3bc(:)]';
% boundary on z = 0
[x1bc,x2bc,x3bc]    = ndgrid(x1vec, x2vec, 0);
pos_bc              = cat(2, pos_bc, [x1bc(:) x2bc(:) x3bc(:)]');
vel_bc              = zeros(size(pos_bc));

%% gather training data for mean flow field
fprintf('------------------------------------------------------------------\n');
fprintf('Training mean flow field:\n');
n_samples   = length(src_range);
pos         = cell(1,n_samples);
vel         = cell(1,n_samples);
% iterate over subdomains
for sidx = 1 : n_samples
    %% load particle cloud
    t_add           = tic;
    s               = src_range(sidx);
    fprintf('loading particle cloud %04d ...\n', s);
    input_file      = sprintf(src_pat, src_dir, src_dset, s);
    ds              = load(input_file);

    %% create mirror copies to expand to [0,2h), [0,2h) domain
    % create mirror image of particles in planes y=h and z=h
    pos_mirror      = ds.xp{1};
    vel_mirror      = ds.up{1};
    % mirror in y=h
    pos_mirror      = cat(2, pos_mirror, [pos_mirror(1,:); 2*flow.h - pos_mirror(2,:); pos_mirror(3,:)]);
    vel_mirror      = cat(2, vel_mirror, diag([1 -1 1]) * vel_mirror);
    % mirror in z=h
    pos_mirror      = cat(2, pos_mirror, [pos_mirror(1,:); pos_mirror(2,:); 2*flow.h - pos_mirror(3,:)]);
    vel_mirror      = cat(2, vel_mirror, diag([1 1 -1]) * vel_mirror);
    % mirror in y=z
    pos_mirror      = cat(2, pos_mirror, pos_mirror([1 3 2], :));
    vel_mirror      = cat(2, vel_mirror, vel_mirror([1 3 2], :));

    %% create mirror copies to expand to antisymmetric [-2h,2h), [-2h,2h) domain
    % antisymmetric mirror image in y=0 plane
    % pos_mirror      = cat(2, pos_mirror, diag([1 -1 1]) * pos_mirror);
    % vel_mirror      = cat(2, vel_mirror, -vel_mirror);
    % % antisymmetric mirror image in z=0 plane
    % pos_mirror      = cat(2, pos_mirror, diag([1 1 -1]) * pos_mirror);
    % vel_mirror      = cat(2, vel_mirror, -vel_mirror);

    %% add data to array
    pos{sidx}       = cat(2, pos_mirror, pos_bc);
    vel{sidx}       = cat(2, vel_mirror, vel_bc); 
end
pos         = cell2mat(pos);
vel         = cell2mat(vel);
n_p_mean    = size(pos,2) / n_samples;

%% report 
rho_p           = n_p_mean / prod(domainSize);
ell_p           = rho_p^(-1/3);% mean particle spacing, mm
k_cut           = pi / ell_p;
k_max           = pi ./ dx;
dx_cut          = pi/k_cut;

fprintf('measurement domain:\n');
fprintf('   %5.1f x %5.1f x %5.1f m\n', flow.h, flow.h, flow.h);
fprintf('   %5.3f x %5.3f x %5.3f mm resolution\n', dx*1e3);
fprintf('   dt = %0.2f ms\n', 1e3*ds.dt);
fprintf('particle concentration:\n')
fprintf('   %0.0f particles\n', n_p_mean);
fprintf('   mean particle spacing   = %0.2f mm\n', 1e3*ell_p);
fprintf('   cutoff wavenumber k_cut = %0.2f m^{-1}\n', k_cut);
fprintf('   maximum wavenumber k_max= %0.2f %0.2f %0.2f m^{-1}\n', k_max);


%% evaluate fit to mean flow
gpmodel.fromPointCloud(pos, vel, ...
    'Scale', sigma_rbf, 'noiseVariance', u_noise_var, ...
    'Homogeneity', [true false false], ...
    'MirrorSymmetry', [false true true], ...
    'MaxIterations', n_max_iter, 'm', 5, 'pgtol', 1e-6);
gpmodel.noiseVariance    = u_noise_var;
gpmodel.accNoiseVariance = a_noise_var;

%% save fitted model
model_file      = sprintf(model_pat, src_dir, src_dset);
fprintf('saving model to %s ... ', model_file);
fs              = struct();
fs.gpmodel      = gpmodel;
fs.flow         = flow;
fs.src_dir      = src_dir;
fs.src_pat      = src_pat;
fs.src_dset     = src_dset;
fs.tstep_range = src_range;
save(model_file, '-fromstruct', fs, '-v7.3');
fprintf('done...\n');

if isunix
    return;
end
%% check mean flow
% sample a set of grid points in the measurement domain
x2pad               = [gpmodel.x2vec 2*flow.h];
x3pad               = [gpmodel.x3vec 2*flow.h];
[x2m,x3m]           = ndgrid(x2pad,x3pad);
query               = [rand()*flow.h*2+0*x2m(:) x2m(:) x3m(:)]';
U_mean              = gpmodel.meanFlow(query);
U_mean              = permute(reshape(U_mean, [3 size(x2m)]), [2 3 1]);
% interpolate reference
U_ref               = zeros(size(query));
for c = 1 : 3
    U_ref(c,:)      = interpn(Vmean.y, Vmean.z, Vmean.U(:,:,c), query(2,:), query(3,:), 'linear');
end
U_ref               = permute(reshape(U_ref, [3 size(x2m)]), [2 3 1]);
% diffrence
U_diff              = U_ref - U_mean;

% plot mean flow
figure();
clf;

layout  = tiledlayout(1,3,'Padding','Compact','TileSpacing','Compact');
ry      = 1 : 2 : n_grid(2);
rz      = 1 : 2 : n_grid(3);
scale   = 10;
U_plot  = {U_mean, U_ref, U_diff};
titstr  = {'Estimated', 'Ground Truth', 'Difference'};

for p = 1 : 3
    % plot estimated mean flow
    nexttile;
    S = pcolor(x2pad/flow.h, x3pad/flow.h, U_plot{p}(:,:,1)/flow.U_bulk, 'EdgeColor','none');
    set(S,'FaceColor','interp');
    hold on;
    quiversc(x2m(ry,rz)/flow.h, x3m(ry,rz)/flow.h, U_plot{p}(ry,rz,2), U_plot{p}(ry,rz,3), scale, 'k');

    axis equal tight xy;
    clim([0 1.2]);
    cb=colorbar;
    title(cb,'$U/U_b$','interpreter','latex','fontsize',font_size)
    set(cb,'TickLabelInterpreter','latex')
    colormap(brewermap(64,'RdBu'));
    xlim([0 2]);
    ylim([0 2]);
    xlabel('$y/h$','interpreter','latex','fontsize',font_size);
    ylabel('$z/h$','interpreter','latex','fontsize',font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    title(titstr{p});
end
clim([-1 1]*0.1)
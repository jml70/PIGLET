%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% plot the linear stochastic estimation of the velocity/accn field

%% input parameters
% path to data
if isunix
    sim_dir         = '/scratch/jml1g18/turtle/p512/';
else
    sim_dir         = 'L:\turtle\p512';
end
sim_name            = 'p512';
sim_pat             = '%s/%s.h5';
particles_pat       = '%s/%s_particles.h5';
correl_pat          = '%s/%s_p%06d_p%06d_eulerian_reference1.mat';
check_pat           = '%s/%s_checkpoint_%d.h5';
% where to save statistics of reconstruction to
recon_pat           = '%s/n%07d/e0/t%06d/s%04d.mat';

% calculate Kriging uncertainty?
b_find_uncertainty  = true;

% range of data to reconstruct
iter_correl         = 6400 : 32 : 8064;
slurm_task_id       = getenv('SLURM_ARRAY_TASK_ID');
if ~isempty(slurm_task_id)
    slurm_task_id   = str2double(slurm_task_id);
    iter0           = iter_correl(slurm_task_id);
else
    iter0           = iter_correl(1);
end

% subset of data to analyse
i_lags              = [3];          % index of time lags to use in correlation tensor
n_box_per_side      = 16;           % split domain into equal parts
n_modes_max         = 10000;        % maximum number of modes for reconstruction
n_downsample        = 8;            % factor by which to downsample # particles
box_range           = 1:n_box_per_side^3;% range of boxes to reconstruct
u_noise_var         = 0;            % variance of random error to add to velocity

%% start parallel pool
pool                = gcp('nocreate');
if isempty(pool)
    pool            = parpool('Threads');
    fprintf('started parallel pool with %d workers\n', pool.NumWorkers);
end

%% load hdf5 with statistics
sim_file            = sprintf(sim_pat, sim_dir, sim_name);
info		        = h5info(sim_file);

n_iter	            = double(h5read(sim_file, '/iteration'));
N		            = double(h5read(sim_file, '/parameters/nx'));
vorticity_moments	= h5read(sim_file, '/statistics/moments/vorticity');
velocity_moments	= h5read(sim_file, '/statistics/moments/velocity');
x                   = (0 : N-1)/N * 2*pi;

% kinematic viscosity
nu                  = h5read(sim_file, '/parameters/nu'); 
% timestep
dt                  = h5read(sim_file, '/parameters/dt');
niter_vel           = double(h5read(sim_file, '/parameters/niter_out'));
niter_stat          = double(h5read(sim_file, '/parameters/niter_stat'));
niter_part          = double(h5read(sim_file, '/parameters/niter_part'));
% checkpoints
checkpoints_per_file= double(h5read(sim_file, '/parameters/checkpoints_per_file'));

% field statistics
% vorticity/dissipation
iter_stat           = (0:niter_stat:n_iter);
sel                 = knnsearch(iter_stat', iter_correl', 'K', 1);
iter_stat           = iter_stat(sel);

enstrophy_t		    = squeeze(vorticity_moments(4,3,sel));
dissipation_t       = nu * enstrophy_t;
% kinetic energy
uiui_t              = squeeze(velocity_moments(1:3,3,sel));
uiui_mean           = mean(uiui_t,2);
uprime              = sqrt(mean(uiui_mean)); % rms velocity fluctuation

% number of particles
n_particles0        = double(h5read(sim_file, '/parameters/nparticles'));
% cut down
n_particles         = round(n_particles0/n_downsample);

% store in structure
flow                = struct();
flow.uprime         = uprime;
flow.enstrophy_t    = enstrophy_t;
flow.disipation_t   = dissipation_t;
flow.u_var_t        = uiui_t;
flow.tstep          = iter_stat;
flow.t              = dt*iter_stat;
flow.dt             = dt;
flow.nu             = nu;
flow.x              = x;
flow.N              = N;
flow.domain         = [1 1 1]*2*pi;
flow.domain_lim     = [0 0 0; 1 1 1]*2*pi;

%% load two-point correlation
correl_file         = sprintf(correl_pat, sim_dir, sim_name, iter_correl([1 end]));
fprintf('loading two-point correlation\n');
fprintf('   load %s\n', correl_file);
fs                  = load(correl_file);
correlation         = fs.correlation;
% select subset of time to correlate
delta_iter          = fs.delta_iter(i_lags);
correlation         = correlation.reduceFeatures(i_lags);
k0                  = find(delta_iter == 0);
n_delta             = length(delta_iter);
iter                = iter0 + delta_iter;

%% define limits for subdomains
box_size            = 2*pi/n_box_per_side; % size of subdomain
n_box               = n_box_per_side^3;
xbox                = (0:n_box_per_side-1)*box_size;
% bottom left corner of subdomain
[x1box,x2box,x3box] = ndgrid(xbox, xbox, xbox);
x0box               = [x1box(:) x2box(:) x3box(:)].';
n_subset            = n_box_per_side^3;

% build grid for reconstruction
N_recon             = N/n_box_per_side;
dx                  = 2*pi/N;
xi                  = (0:N_recon-1)/N * 2*pi;
xi_lim              = [0 2*pi*N_recon/N] - dx/2;
[x1i,x2i,x3i]       = ndgrid(xi,xi,xi);
ximat               = [x1i(:) x2i(:) x3i(:)].';
n_i                 = size(ximat,2);

% define error for particle position
x_noise_var         = u_noise_var*dt^2;

fprintf('%d subsets to reconstruct\n', n_subset);
fprintf('%d points per subset\n', n_i);

%% load particles
xp_t            = cell(1, n_delta);
up_t            = cell(1, n_delta);
for k = 1 : n_delta
    fprintf('read particles at t=%d\n', iter(k));
    % optionally load subset for testing
    part_file       = sprintf(particles_pat, sim_dir, sim_name);
    xp              = h5read(part_file, sprintf('/tracers0/position/%d', iter(k)), [1 1], [3 n_particles]);
    up              = h5read(part_file, sprintf('/tracers0/velocity/%d', iter(k)), [1 1], [3 n_particles]);
    xp              = mod(xp,2*pi);
    % store in cell
    xp_t{k}         = xp;
    up_t{k}         = up;
end

fprintf('loaded %d particles\n', n_particles);

%% load fourier space velocity field at t0
checkpoint0     = sprintf(check_pat, sim_dir, sim_name, floor(iter0/(niter_vel*checkpoints_per_file)));
fprintf('loading velocity %06d/%s ...\n', iter0, checkpoint0);
if ~exist('ui_full','var')
    ui_full     = turtle_read_checkpoint_velocity_phys(checkpoint0, iter0);
end

%% make output directory
recon_file      = sprintf(recon_pat, sim_dir, n_particles, iter0, 0);
recon_dir       = fileparts(recon_file);
if exist(recon_dir, 'dir') == 0
    mkdir(recon_dir);
end
clear recon_file;

%% evaluate reconstruction for each sub-cube

for s = box_range
    %% define reconstructed region
    tic;
    x1ref           = x0box(1,s) + xi;
    x2ref           = x0box(2,s) + xi;
    x3ref           = x0box(3,s) + xi;
    x1lim           = x0box(1,s) + xi_lim;
    x2lim           = x0box(2,s) + xi_lim;
    x3lim           = x0box(3,s) + xi_lim;
    fprintf('cube %d, [%f,%f], [%f,%f], [%f,%f]\n', s, x1lim, x2lim, x3lim);
    [ii,d1]         = knnsearch(x(:), x1ref(:), 'K', 1);
    [jj,d2]         = knnsearch(x(:), x2ref(:), 'K', 1);
    [kk,d3]         = knnsearch(x(:), x3ref(:), 'K', 1);
    ui_ref          = ui_full(ii,jj,kk,:);
    % volume of reconstructed region
    V_recon         = diff(x1lim) * diff(x2lim) * diff(x3lim);
    assert(max(abs([d1;d2;d3])) < eps(4*pi), 'reconstruction grid points do not map to reference grid points');

    %% extract subset of particles and velocities
    xp          = cell(1, n_delta);
    up          = cell(1, n_delta);
    np          = zeros(1, n_delta);
    for k = 1 : n_delta
        sel     = mod(xp_t{k} - x0box(:,s) + pi, 2*pi) - pi;
        sel     = all(sel >= xi_lim(1) & sel < xi_lim(2), 1);
        xp{k}   = xp_t{k}(:, sel) - x0box(:,s);
        up{k}   = up_t{k}(:, sel);
        np(k)   = nnz(sel);
    end

    %% add noise to particle position and velocity
    xp_ref      = xp;
    up_ref      = up;
    for k = 1 : n_delta
        u_noise = randn(3, np(k)) * sqrt(u_noise_var);
        x_noise = randn(3, np(k)) * sqrt(x_noise_var);
        up{k}   = up_ref{k} + u_noise;
        xp{k}   = xp_ref{k} + x_noise;
    end

    %% reconstruct
    if b_find_uncertainty
        % do reconstruction and estimate reconstruction uncertantinty
        [ui_kriging, ui_uncertainty] = correlation.interpolate(xp, up, ximat, 1:n_delta, k0, n_modes_max);
    else
        % do reconstruction only
        ui_kriging      = correlation.interpolate(xp, up, ximat, 1:n_delta, k0, n_modes_max);
        ui_uncertainty  = nan(size(ui_kriging));
    end
    ui_kriging      = reshape(ui_kriging, [3 N_recon N_recon N_recon]);
    ui_uncertainty  = reshape(ui_uncertainty, [3 N_recon N_recon N_recon]);
    ui_kriging      = permute(ui_kriging, [2 3 4 1]);
    ui_uncertainty  = permute(ui_uncertainty, [2 3 4 1]);

    %% correlation coefficient
    R_kriging       = sum(ui_ref .* ui_kriging, 'all') ./ sqrt(sum(ui_kriging.^2,'all') * sum(ui_ref.^2, 'all'));
    fprintf('   correlation coefficient = %f\n', R_kriging);

    %% save reconstruction to file
    % uses same format as tcf_kriging
    recon_file  = sprintf(recon_pat, sim_dir, n_particles, iter0, s);
    fprintf('saving reconstruction to %s\n', recon_file);
    fs          = struct();
    % dataset
    fs.src_dir  = sim_dir;
    fs.simname  = sim_name;
    fs.n_downsample=n_downsample;
    fs.flow     = flow;
    % grid
    fs.x1vec    = xi;
    fs.x2vec    = xi;
    fs.x3vec    = xi;
    fs.domain   = diff(xi_lim) * [1 1 1];
    fs.domain_lim= xi_lim(:)*[1 1 1];
    % timestep which was reconstructed and offset within domain
    fs.tstep0   = iter0;
    fs.t0       = dt*iter0;
    fs.xoffset  = x0box(:,s);
    % input to reconstruction
    fs.tstep    = iter;
    fs.t        = dt*iter;
    fs.dt       = dt;
    fs.xp       = xp;
    fs.up       = up;
    fs.np       = np;
    % reference particle cloud
    fs.u_noise_var = u_noise_var;
    fs.xp_ref   = xp_ref;
    fs.up_ref   = up_ref;
    % output of reconstruction
    fs.ui_recon = ui_kriging;
    fs.ui_ref   = ui_ref;
    fs.ui_uncertainty=ui_uncertainty;
    save(recon_file, '-struct', 'fs');

    %% debug plot: error
    continue;
    figure(1);
    clf;
    iz=16;
    c_lim = [0 .25]*uprime^2;
    xpart = xp{1};
    rng   = abs(xpart(3,:) - xi(iz)) < dx;

    ui_uncertainty_sum  = sum(ui_uncertainty, 4);
    ui_error            = ui_kriging - ui_ref;
    ui_error_sum        = sum(ui_error.^2,4);
    % reconstruction and reconstruction uncertainty
    subplot(1,2,1);
    S1 = pcolor(x1i(:,:,iz), x2i(:,:,iz), ui_uncertainty_sum(:,:,iz));
    set(S1,'FaceColor', 'interp', 'EdgeColor', 'none');
    hold on;
    quiver(x1i(:,:,iz), x2i(:,:,iz), ui_kriging(:,:,iz,1), ui_kriging(:,:,iz,2), 'r-');
    quiver(x1i(:,:,iz), x2i(:,:,iz), ui_ref(:,:,iz,1), ui_ref(:,:,iz,2), 'k-');
    plot(xpart(1,rng), xpart(2,rng), 'ro', 'markersize', 4, 'markerfacecolor', 'r');
    axis equal xy;
    xlim(xi_lim); ylim(xi_lim);
    caxis(c_lim);
    colorbar;
    set(gca,'ticklabelinterpreter','latex','fontsize',20);
    xlabel('$x$', 'interpreter', 'latex', 'fontsize',20);
    ylabel('$y$', 'interpreter', 'latex', 'fontsize',20);

    % actual reconstruction error
    subplot(1,2,2);
    S2 = pcolor(x1i(:,:,iz), x2i(:,:,iz), ui_error_sum(:,:,iz));
    set(S2,'FaceColor', 'interp', 'EdgeColor', 'none');
    hold on;
    quiver(x1i(:,:,iz), x2i(:,:,iz), ui_kriging(:,:,iz,1), ui_kriging(:,:,iz,2), 'r-');
    quiver(x1i(:,:,iz), x2i(:,:,iz), ui_ref(:,:,iz,1), ui_ref(:,:,iz,2), 'k-');
    plot(xpart(1,rng), xpart(2,rng), 'ro', 'markersize', 4, 'markerfacecolor', 'r');
    axis equal xy;
    xlim(xi_lim); ylim(xi_lim);
    caxis(c_lim);
    colorbar;
    set(gca,'ticklabelinterpreter','latex','fontsize',20);
    xlabel('$x$', 'interpreter', 'latex', 'fontsize',20);
    ylabel('$y$', 'interpreter', 'latex', 'fontsize',20);

    colormap(parula);
end

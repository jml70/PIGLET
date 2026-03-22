%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% test accelertion and velocity fields from turtle output
addpath([pwd '/../']);
makepath;

%% input parameters
if ispc
    sim_dir         = 'L:\turtle\p256';
    sim_name        = 'p128';
else
    sim_dir         = '/scratch/jml1g18/turtle/p512_decay';
    sim_name        = 'p512';
end
sim_pat             = '%s/%s.h5';
check_pat           = '%s/%s_checkpoint_%d.h5';
particles_pat       = '%s/%s_particles.h5';
iter0               = 16384+32;
n_downsample        = 8;

%% load parameters 
sim_file            = sprintf(sim_pat, sim_dir, sim_name);
flow                = turtle_parameters(sim_file);

% define grid
x1vec               = (0:flow.N-1)/flow.N * 2*pi;
x2vec               = x1vec;
x3vec               = x1vec;
nu                  = flow.nu;

% timestep
dt                  = flow.parameters.dt;
niter_vel           = double(flow.parameters.niter_out);

% checkpoints
checkpoints_per_file= double(flow.parameters.checkpoints_per_file);

% number of particles
n_particles         = double(flow.parameters.nparticles);
n_particles         = n_particles/n_downsample;

%% load fourier space velocity field at t0
checkpoint0         = sprintf(check_pat, sim_dir, sim_name, floor(iter0/(niter_vel*checkpoints_per_file)));
fprintf('loading velocity %06d/%s ...\n', iter0, checkpoint0);
ui_phys             = turtle_read_checkpoint_velocity_phys(checkpoint0, iter0);

%% load particle velocity point cloud
fprintf('loading %d particles\n', n_particles);
part_file           = sprintf(particles_pat, sim_dir, sim_name);
xp_ref              = h5read(part_file, sprintf('/tracers0/position/%d', iter0), [1 1], [3 n_particles]);
up_ref              = h5read(part_file, sprintf('/tracers0/velocity/%d', iter0), [1 1], [3 n_particles]);
ap_ref              = h5read(part_file, sprintf('/tracers0/acceleration/%d', iter0), [1 1], [3 n_particles]);
% constrain to [0,2pi) domain
xp_ref              = mod(xp_ref, 2*pi);

%% evaluate Fourier weights
% ui_four is 3,1,N,N,N
fprintf('evaluating fourier weights...\n');
ui_four             = permute(ui_phys, [4 5 1 2 3]);
ui_four             = fft(fft(fft(ui_four, [], 5), [], 4), [], 3);

%% create a HomogeneousGP object
fprintf('building Homogeneous GP model...\n')
gpmodel             = HomogeneousGP(x1vec, x2vec, x3vec);
gpmodel.nu          = nu;

%% evaluate velocity on tracers
fprintf('querying velocity on tracers...\n');
up_test             = gpmodel.designMatrixProduct(ui_four, xp_ref);
up_error            = up_test - up_ref;
up_error_rms        = rms(up_error(:));
u_prime             = rms(up_ref(:));
fprintf('rms error: %g (u'' = %g, SNR = %g dB)\n', up_error_rms, u_prime, -20*log10(up_error_rms/u_prime));

%% evaluate acceleration on tracers
fprintf('evaluating acceleration on tracers...\n');
ap_test             = gpmodel.acceleration(xp_ref, ui_four);
ap_error            = ap_test - ap_ref;
ap_error_rms        = rms(ap_error(:));
a_prime             = rms(ap_ref(:));
fprintf('rms error: %g (a'' = %g, SNR = %g dB)\n', ap_error_rms, a_prime, -20*log10(ap_error_rms/a_prime));

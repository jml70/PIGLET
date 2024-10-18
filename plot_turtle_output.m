%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% summarise statistics from TurTLE

%% input parameters
sim_dir     = 'L:\turtle\p512';
sim_name    = 'p512';
sim_pat     = '%s/%s.h5';
check_pat   = '%s/%s_checkpoint_%d.h5';
font_size   = 24;

%% load hdf5 with statistics
sim_file            = sprintf(sim_pat, sim_dir, sim_name);
info		        = h5info(sim_file);

n_iter	            = double(h5read(sim_file, '/iteration'));
N		            = double(h5read(sim_file, '/parameters/nx'));
vorticity_moments	= h5read(sim_file, '/statistics/moments/vorticity');
velocity_moments	= h5read(sim_file, '/statistics/moments/velocity');
%wslice				= h5read(sim_file, '/statistics/0slices/vorticity/real');
kx                  = h5read(sim_file, '/kspace/kx');
ky                  = h5read(sim_file, '/kspace/ky');
kz                  = h5read(sim_file, '/kspace/kz');
dx                  = 2*pi/N;
kmax                = pi/dx;
x                   = (0:N-1)/N * 2*pi;

% kinematic viscosity
nu                  = h5read(sim_file, '/parameters/nu'); 
% timestep
dt                  = h5read(sim_file, '/parameters/dt');
niter_vel           = double(h5read(sim_file, '/parameters/niter_out'));
niter_stat          = double(h5read(sim_file, '/parameters/niter_stat'));
niter_part          = double(h5read(sim_file, '/parameters/niter_part'));
% checkpoints
checkpoints_per_file= double(h5read(sim_file, '/parameters/checkpoints_per_file'));
iter                = 0 : niter_vel : n_iter;

%acc_on              = logical(h5read(sim_file, '/parameters/tracers0_acc_on'));
%tracer_int_steps    = h5read(sim_file, '/parameters/tracers0_integration_steps');
%tracer_interpolator = h5read(sim_file, '/parameters/tracers0_interpolator');
%fprintf('tracers integrated with %d-step and %s interpolator\n', tracer_int_steps, tracer_interpolator);

% moments is 4 x 10 x n_iter
% rows 1:3 are component
% row 4 is magnitude
% col 1 is minimum
% col 2-9 are 1st to 8th moments
% col 10 is maximum
enstrophy_t		    = squeeze(vorticity_moments(4,3,:));
uu_t                = squeeze(velocity_moments(1:3,3,:));
tke_t               = 0.5 * squeeze(velocity_moments(4,3,:));
%w0_t				= squeeze(wslice(:,1,1,:));
iter_stat           = (0:niter_stat:n_iter);
t                   = iter_stat*dt;


% basic turbulence parameters
dissipation_t       = nu * enstrophy_t;
tau_eta_t           = enstrophy_t.^-0.5;
uprime_t            = sqrt(2*tke_t/3);
lambda_t            = sqrt(15)*tau_eta_t.*uprime_t;
Re_lambda_t         = uprime_t.*lambda_t / nu;
eta_t               = sqrt(nu.*tau_eta_t);
% average over 
dissipation_mean    = mean(dissipation_t(256:end));
tau_eta             = sqrt(nu/dissipation_mean);
eta                 = sqrt(nu*tau_eta);
% tracer info


%% plot Reynolds number over time
figure(1);
clf;
plot(t/tau_eta, Re_lambda_t, 'k.-');
pbaspect([4/3 1 1]);
set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
xlabel('$t/\tau_\eta$', 'interpreter', 'latex','fontsize',font_size);
ylabel('$Re_\lambda$', 'interpreter', 'latex','fontsize',font_size);
return;

%% read vorticity snapshot
i_checkpoint        = n_iter;
i_snapshot          = find(iter_stat == i_checkpoint);
checkpoint_file     = sprintf(check_pat, sim_dir, sim_name, floor(i_checkpoint/(niter_vel*checkpoints_per_file)));
w_phys              = turtle_read_checkpoint_vorticity_phys(checkpoint_file, i_checkpoint);

% check enstrophy
enstrophy_snapshot  = mean(w_phys.^2,'all')*3;
fprintf('snapshot enstrophy: %g\n', enstrophy_snapshot);
fprintf('enstrophy(t_snap):  %g\n', enstrophy_t(i_snapshot));

%% read velocity snapshot
u_phys              = turtle_read_checkpoint_velocity_phys(checkpoint_file, i_checkpoint);
uu_snapshot         = squeeze(mean(u_phys.^2,[1 2 3]));
tke_snapshot        = 0.5*sum(uu_snapshot);
fprintf('snapshot energy: %g %g %g\n', uu_snapshot);
fprintf('uiui(t_snap):    %g %g %g\n', uu_t(:,i_snapshot));

%% plot snapshot
figure(2);
clf;
imagesc(x, x, u_phys(:,:,1,1));
axis equal tight xy;
xlabel('$x$','interpreter','latex','fontsize',font_size);
ylabel('$y$','interpreter','latex','fontsize',font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
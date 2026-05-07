%% input parameters
sim_dir     = 'L:\turtle\p512_decay';
sim_name    = 'p512';
sim_pat     = '%s/%s.h5';
t_checkpoint= 16416;
check_pat   = '%s/%s_checkpoint_%d.h5';
font_size   = 24;

%% load hdf5 with statistics
sim_file            = sprintf(sim_pat, sim_dir, sim_name);
info		        = h5info(sim_file);

n_iter	            = double(h5read(sim_file, '/iteration'));
N		            = double(h5read(sim_file, '/parameters/nx'));
vorticity_moments	= h5read(sim_file, '/statistics/moments/vorticity');
velocity_moments	= h5read(sim_file, '/statistics/moments/velocity');
kx                  = h5read(sim_file, '/kspace/kx');
ky                  = h5read(sim_file, '/kspace/ky');
kz                  = h5read(sim_file, '/kspace/kz');
% spectra
Eij_spectra         = h5read(sim_file, '/statistics/spectra/velocity_velocity');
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
epsilon_t           = nu * enstrophy_t;
tau_eta_t           = enstrophy_t.^-0.5;
uprime_t            = sqrt(2*tke_t/3);
lambda_t            = sqrt(15)*tau_eta_t.*uprime_t;
Re_lambda_t         = uprime_t.*lambda_t / nu;
eta_t               = sqrt(nu.*tau_eta_t);
% average over 
epsilon_ref         = epsilon_t(end);
tau_eta             = sqrt(nu/epsilon_ref);
eta                 = sqrt(nu*tau_eta);
% tracer info

%% compute energy from 3D spectrta
E3D_spectrum        = 0.5*squeeze(Eij_spectra(1,1,:,end) + Eij_spectra(2,2,:,end) + Eij_spectra(3,3,:,end));
E3D_tke             = trapz(kx, E3D_spectrum);

fprintf('at t=%g\n', t(end));
fprintf('tke from 3D spectrum: %g\n', E3D_tke);
fprintf('tke from vel field:   %g\n', tke_t(end));

%% read velocity snapshot
checkpoint_file     = sprintf(check_pat, sim_dir, sim_name, t_checkpoint/32);
u_phys              = turtle_read_checkpoint_velocity_phys(checkpoint_file, t_checkpoint);
uu_snapshot         = squeeze(mean(u_phys.^2,[1 2 3]));
tke_snapshot        = 0.5*sum(uu_snapshot);
fprintf('snapshot energy: %g %g %g\n', uu_snapshot);

%% compute energy spectrum
E11_ary             = cell(1,3);
E11_tke             = zeros(1,3);
RLL_ary             = cell(1,3);
for c = 1 : 3
    u1_four             = fft(u_phys(:,:,:,c), [], c);
    E11                 = mean(abs(u1_four).^2, setdiff(1:3,c))/N^2;
    RLL_ary{c}          = ifft(E11(:))*N;
    E11                 = fftshift(E11(:));
    E11_tke(c)          = 3/2 * trapz(k1vec, E11);
    E11_ary{c}          = E11;

    fprintf('velocity variance from spectrum: %g\n', E11_tke(c)*2/3);
    fprintf('velocity variance from direct:   %g\n', uu_snapshot(c));
end

%% plot energy spectrum
figure(1);
clf;
E11_mean = mean(cell2mat(E11_ary),2);
E11_min  = min(cell2mat(E11_ary),[],2);
E11_max  = max(cell2mat(E11_ary),[],2);
loglog(kx*eta, E3D_spectrum, 'k-', 'Color', [1 1 1]*0.5, 'LineWidth', 2, 'DisplayName', '$E$ DNS');
hold on;
loglog(k1vec(k1vec>0)*eta, E11_mean(k1vec>0), 'k--', 'Color', [1 1 1]*0.5, 'LineWidth', 2, 'DisplayName', '$E_{11}$ DNS');

xlabel('$\kappa \eta$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$E_{11}(\kappa), E(\kappa)$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'fontsize',font_size,'ticklabelinterpreter','latex');
ylim([1e-10 1]);
xlim([k1vec(2)*eta max(k1vec)*eta]);
set(legend,'interpreter','latex','location','south')
pbaspect([4/3 1 1]);
set(gca,'ytick',10.^(-12:2:0));
set(gca,'xtick',10.^(-4:1));

%% compare autocorrelation function
figure(12);
clf;
RLL_mean = mean(cell2mat(RLL_ary), 2);
RLL_max  = max(cell2mat(RLL_ary),[],2);
RLL_min  = min(cell2mat(RLL_ary),[],2);
eta_ref=eta;

patch([x flip(x)]/eta_ref, [RLL_min'/RLL_min(1) flip(RLL_max')/RLL_max(1)], [1 1 1]*0.8, ...
    'EdgeColor','none', ...
    'HandleVisibility','off')
hold on;
plot(x/eta_ref, RLL_mean/RLL_mean(1), 'k-', 'LineWidth', 2, 'DisplayName', 'DNS Ref');

pbaspect([4/3 1 1]);
ylim([0 1]);
xlim([0 x(end)/eta_ref]);
xlabel('$r/\eta$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$R_{LL}/{u''}^2$', 'interpreter', 'latex', 'fontsize', font_size);
set(legend,'interpreter','latex','fontsize',font_size,'location','southeast','numcolumns',2);
set(gca,'fontsize',font_size,'TickLabelInterpreter','latex');
hold on;

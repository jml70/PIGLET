%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% accumulate two-point, two-time correlation 
makepath;

%% input parameters
%sim_dir             = 'L:\turtle\p256kMeta1.5';
%sim_name            = 'p256';
sim_dir             = 'L:\turtle\p512\';
sim_name            = 'p512';
sim_pat             = '%s/%s.h5';
check_pat           = '%s/%s_checkpoint_%d.h5';
correl_pat          = '%s/%s_u%06d_u%06d.mat';
eulerian_pat        = '%s/%s_eulerian_t%06d_t%06d_lag%+06d.mat';

iter0_range         = 8160 : 1024 : 16352;
lag                 = 0;        % time lag, in number of iterations

font_size           = 24;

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

% vorticity/dissipation
enstrophy_t		    = squeeze(vorticity_moments(4,3,:));
dissipation_t       = nu * enstrophy_t;

% kinetic energy
uu_t                = squeeze(velocity_moments(1:3,3,:));
uuu_t               = squeeze(velocity_moments(1:3,4,:));
uuuu_t              = squeeze(velocity_moments(1:3,5,:));
iter_stat           = (0:niter_stat:n_iter);

%% accumulate
iter1_range         = iter0_range + lag;
i0_stat             = knnsearch(iter_stat(:), iter0_range(:), 'K', 1);
i1_stat             = knnsearch(iter_stat(:), iter1_range(:), 'K', 1);

uu_mean0            = mean(uu_t(:,i0_stat),2);
uu_mean1            = mean(uu_t(:,i1_stat),2);

n_correlations      = length(iter0_range);

uivj_xk             = zeros([N 3 3 3]);

for n = 1 : n_correlations
    %% load two-point two time from file
    it0             = iter0_range(n);
    it1             = iter1_range(n);
    correl_file     = sprintf(correl_pat, sim_dir, sim_name, sort([it0, it1]));
    fprintf('loading %s\n', correl_file);
    fs              = load(correl_file);
    % convert to uivj_xk(x, k, i, j)
    fs.uivj_xk      = permute(fs.uivj_xk, [1 3 4 2]);
    
    uivj_xk         = uivj_xk + fs.uivj_xk / n_correlations;
end

%% evaluate longitudinal and transverse correlation
% longitudinal structure function
R_LL            = 1/3 * (uivj_xk(:,1,1,1) + uivj_xk(:,2,2,2) + uivj_xk(:,3,3,3));
% transverse structure function
R_NN            = 1/6 * (uivj_xk(:,1,1,2) + uivj_xk(:,1,1,3) + uivj_xk(:,2,2,1) + uivj_xk(:,2,2,3) + uivj_xk(:,3,3,1) + uivj_xk(:,3,3,2));


%{
% use continuity to derive 
kvec            = kz;
E11_x1          = fft(R_LL, [], 1);
dRLL            = ifft(E11_x1 .* (1i*kvec), [], 1, 'symmetric');
R_NN_cont       = R_LL + 1/2 * x(:) .* dRLL;
%}

uvar            = 1/3 * (R_LL(x==0) + 2*R_NN(x==0));

%% create two-point correlation structure
csum            = struct();
csum.xvec       = mod(fftshift(x) + pi, 2*pi) - pi;
csum.rvec       = x(x>=0);
csum.uu_LL      = fftshift(R_LL);
csum.uu_NN      = fftshift(R_NN);
csum.pp_uu_LL   = spline(csum.xvec(:), csum.uu_LL(:));
csum.pp_uu_NN   = spline(csum.xvec(:), csum.uu_NN(:));
csum.n_x        = length(csum.xvec);
csum.n_r        = length(csum.rvec);
csum.sim_dir    = sim_dir;
csum.sim_name   = sim_name;
csum.it0        = iter0_range;
csum.it1        = iter1_range;
csum.lag        = lag;

%% save
csum_name       = sprintf(eulerian_pat, sim_dir, sim_name, iter0_range([1 end]), lag);
fprintf('saving to %s\n', csum_name);
save(csum_name, '-struct', 'csum');

%% debug: plot autocorrelation
uvar = sqrt(mean(uu_mean0) * mean(uu_mean1));

figure(2);
clf;
subplot(2,1,1);
hold on;
for c = 1 : 3
    plot(x, uivj_xk(:,c,c,c) ./ uvar, '.-');
end
plot(x, R_LL/uvar, 'k-', 'linewidth', 2);
pts = fnplt(csum.pp_uu_LL);
plot(pts(1,:), pts(2,:)/uvar, 'k+')

xlabel('$x$','Interpreter','latex','fontsize',font_size);
ylabel('$R_{ii}(x \mathbf{e}_i)$','Interpreter','latex','fontsize',font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
xlim([0 2*pi]);
ylim([-.2 1]);

subplot(2,1,2);
hold on;
for i = 1 : 3
    for j = setdiff(1:3,i)
        plot(x, uivj_xk(:,j,j,i) ./ uvar, '.-');
    end
end
plot(x, R_NN/uvar, 'k-', 'linewidth', 2);
pts = fnplt(csum.pp_uu_NN);
plot(pts(1,:), pts(2,:)/uvar, 'k+');
xlabel('$x$','Interpreter','latex','fontsize',font_size);
ylabel('$R_{ii}(x \mathbf{e}_j)$','Interpreter','latex','fontsize',font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
xlim([0 2*pi]);
ylim([-.2 1]);

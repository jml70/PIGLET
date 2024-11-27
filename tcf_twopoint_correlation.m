%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% based on 3D velocity field snapshots of turbulent channel flow
% build two point correlation function

addpath([pwd '/../shenfun']);

%% input parameters
src_dir         = 'L:\shenfun\Re180\';
if isunix
    src_dir     = '/scratch/jml1g18/tcf/Re180/';
end
simname         = 'Re180_128_192_192';  
sim_pat         = '%s/%s.h5';
vel_pat         = '%s/%s_U.h5';
correl_pat      = '%s/%s_cospectrum_lag%06d.mat';
font_size       = 20;

delta_iter_range= 0;
t_range         = [50000 60000];

k2skip          = 3; % factor by which to downsample in k2 direction
k3skip          = 6; % factor by which to downsample in k3 direction

slurm_task_id   = getenv('SLURM_ARRAY_TASK_ID');
if ~isempty(slurm_task_id)
    slurm_task_id   = str2double(slurm_task_id);
    delta_iter      = delta_iter_range(slurm_task_id);
else
    delta_iter      = delta_iter_range(1);            % time lag between iterations
end

%% start parallel pool
pool            = gcp('nocreate');
if isempty(pool)
    pool        = parpool('Threads');
end

%% get simulation information from particle file
sim_file        = sprintf(sim_pat, src_dir, simname);
info            = shenfun_read_parameters(sim_file);
flow            = info.flow;
% domain size
domain_lim      = flow.domain;
H               = [-1 1]*domain_lim(:,1);
L               = [-1 1]*domain_lim(:,2);
W               = [-1 1]*domain_lim(:,3);
domain          = [H L W];
h               = H/2; % half height
u_tau           = flow.u_tau;

%% get range of timesteps to analyse
% choose a subset of timesteps
dt              = flow.dt;
tstep           = t_range(1) : flow.modsave : t_range(end);
tstep           = tstep(1:10:end);% truncate
n_tstep         = length(tstep);
t               = dt*tstep;

fprintf('velocity data available at t=%d .. %d\n', tstep([1 end]));

%% load velocity field and mesh
vel_file        = sprintf(vel_pat, src_dir, simname);
[x1mesh,x2mesh,x3mesh] = shenfun_read_mesh(vel_file);
simsize         = [length(x1mesh) length(x2mesh) length(x3mesh)];

% grid spacing
dx2             = mean(diff(x2mesh));
dx3             = mean(diff(x3mesh));
[x1m,x2m,x3m]   = ndgrid(x1mesh, x2mesh, x3mesh);

% define wavenumber axis
k2vec_pad       = [0:simsize(2)/2, -simsize(2)/2:-1] / simsize(2) * 2*pi / dx2;
k3vec_pad       = [0:simsize(3)/2, -simsize(3)/2:-1] / simsize(3) * 2*pi / dx3;
% cut down wavenumber resolution by specified factor
ik2             = [1 : k2skip : simsize(2)/2+1, simsize(2)/2+2: k2skip : simsize(2)+1];
ik3             = [1 : k3skip : simsize(3)/2+1, simsize(3)/2+2: k3skip : simsize(3)+1];
k2vec           = k2vec_pad(ik2);
k3vec           = k3vec_pad(ik3);
n_k2            = length(ik2);
n_k3            = length(ik3);

% define size of grid for two point correlation
n_x1p           = simsize(1);
n_x1            = simsize(1);
n_x2            = n_k2;
n_x3            = n_k2;
x1prime         = x1mesh;
x1vec           = x1mesh;
x2vec           = (-(n_k2-1)/2 : (n_k2-1)/2) * dx2;
x3vec           = (-(n_k3-1)/2 : (n_k3-1)/2) * dx3;

%% iterate over velocity fields to evaluate mean
fprintf('evaluating mean velocity profile...\n');
ui_mean     = zeros([simsize(1) 3]);
ui_var      = zeros([simsize(1) 3]);
for n = 1 : n_tstep
    %% load velocity
    fprintf('[%04d/%04d] loading velocity...\n', n, n_tstep);
    tload   = tstep(n);
    ui      = shenfun_read_velocity(vel_file, tload);
    %% save
    ui_mean = ui_mean + squeeze(mean(ui   , [2 3])) / n_tstep;
    ui_var  = ui_var  + squeeze(mean(ui.^2, [2 3])) / n_tstep;
end
ui_var      = ui_var - ui_mean.^2;

%% iterate to build correlation function
fprintf('evaluating velocity correlation function...\n');
%Rij_mean        = zeros([n_x1p n_x1 n_x2 n_x3 3 3]);
Rij_cospectrum  = zeros([n_x1p n_x1 n_k2 n_k3 3 3]);

for n = 1 : n_tstep
    %% load velocity at t1
    tload   = tstep(n);
    tic;
    fprintf('[%04d/%04d] loading velocity at t=%d...\n', n, n_tstep, tload);
    ui      = shenfun_read_velocity(vel_file, tload);
    % Reynolds decomposition
    ui      = ui - reshape(ui_mean, [simsize(1) 1 1 3]);
    
    %% load velocity at t2=t1+tau
    tload   = tstep(n)+delta_iter;
    fprintf('            loading velocity at t=%d...\n', tload);
    vi      = shenfun_read_velocity(vel_file, tload);
    % Reynolds decomposition
    vi      = vi - reshape(ui_mean, [simsize(1) 1 1 3]);

    %% Fourier transform in-place over x2 and x3 dimensions
    % pad with circularly symmetric repetition
    ui      = padarray(ui, [0 1 1 0], 'circular', 'post');
    vi      = padarray(vi, [0 1 1 0], 'circular', 'post');
    % Fourier transform
    ui      = fft(fft(ui, [], 3), [], 2);
    vi      = fft(fft(vi, [], 3), [], 2);
    % truncate fourier modes
    ui      = ui(:, ik2, ik3, :);
    vi      = vi(:, ik2, ik3, :);

    %% accumulate cospectrum
    ui      = reshape(ui, n_x1p, 1, n_k2, n_k3, 3, 1);
    vi      = reshape(vi, 1, n_x1,  n_k2, n_k3, 1, 3);
    Rij_cospectrum = Rij_cospectrum + conj(ui).*vi / n_tstep;
    fprintf('took %0.3fs\n', toc);
end

% account for normalisation of Fourier transform
Rij_cospectrum = Rij_cospectrum / prod(simsize(2:3));
% inverse transform
Rij_mean = ifft(ifft(Rij_cospectrum,[],4),[],3, 'symmetric');
% fourier shift
Rij_mean = fftshift(fftshift(Rij_mean,4),3);

%% check definite condition
fprintf('solving for eigenvalues...\n');
Rij_mineig  = zeros(n_k2,n_k3);
for k2idx = 1 : n_k2
    for k3idx = 1 : n_k3
        R       = permute(Rij_cospectrum(:,:,k2idx,k3idx,:,:), [1 5 2 6 3 4]);
        R       = reshape(R, n_x1*3, n_x1*3);
        R       = 1/2*(R+R');
        lambda  = eig(R);
        Rij_mineig(k2idx,k3idx) = min(lambda);
    end
end
fprintf('minimum eigenvalue: %g\n', min(Rij_mineig(:)));

%% extract velocity variance from cross-correlation
ui_var2 = zeros(simsize(1), 3);
for ix1 = 1 : n_x1p
    for c = 1 : 3
        ui_var2(ix1,c) = Rij_mean(ix1, ix1, x2vec==0, x3vec==0, c, c);
    end
end
fprintf('difference between autocorrelation variance and explicit variance:\n');
disp(norm(ui_var-ui_var2));

%% save to file
correl_file = sprintf(correl_pat, src_dir, simname, delta_iter);
fprintf('saving to %s...\n', correl_file);
save(correl_file, ...
    'src_dir', 'simname', 'vel_pat', ...
    'dt', 't', 'tstep', 'n_tstep', 'delta_iter', ...
    'x1mesh', 'x2mesh', 'x3mesh', 'simsize', 'domain', ...
    'n_x1p', 'n_x1', 'n_x2', 'n_x3', ...
    'x1prime', 'x1vec', 'x2vec', 'x3vec', ...
    'ui_mean', 'ui_var', ...
    'Rij_mean', ...
    '-v7.3');
fprintf('done\n');

%% plot velocity variance
figure(2);
clf;
cmap=colororder;
for c = 1 : 3
    legstr=sprintf('$\\langle u_%d^2 \\rangle$ direct', c);
    plot(x1mesh, ui_var(:,c)/u_tau^2, '-', 'DisplayName', legstr, 'color', cmap(c,:))
    hold on;
    legstr=sprintf('$\\langle u_%d^2 \\rangle$', c);
    plot(x1mesh, ui_var2(:,c)/u_tau^2, '.', 'color', cmap(c,:), 'HandleVisibility', 'off');
end
set(legend,'location','north','interpreter','latex')
xlabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$\langle u_i^2 \rangle^+$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca, 'TickLabelInterpreter', 'latex', 'Fontsize', font_size);

%% plot velocity autocorrelation function
figure(1);
clf;
ix1_range   = [8 16 32 64];
n_tiles     = length(ix1_range);
ix2         = simsize(2)/2;
layout      = tiledlayout(2,2, 'TileSpacing', 'compact', 'Padding', 'compact');
cmap        = redblue;
cmap([1 end],:) = 0;
c=2;

for ix1 = ix1_range
    %% normalise cross-correlation function
    ix3 = find(x3vec==0);
    Ruu = squeeze(Rij_mean(ix1,:,:,ix3,c,c)) ./ sqrt(ui_var(:,c) .* ui_var(ix1,c));
    Ruu_max=max(Ruu,[],'all');
    [i1max,i2max,~] = find(Ruu == Ruu_max);
    fprintf('Ruu = %f at ix1=%d, ix2=%d\n', Ruu_max, i1max, i2max);
    %% draw correlation plane 
    nexttile; 
    S1 = pcolor(x2vec, x1vec, Ruu) ;
    hold on;
    %quiver(x2mesh, x1mesh, ...
    %    circshift(Rij_mean(:,:,ix1,2,1), ix2-1, 2), ...
    %    circshift(Rij_mean(:,:,ix1,1,1), ix2-1, 2), 'k');
    plot(x2vec(i2max), x1vec(i1max), 'go');
    plot(0, x1vec(ix1), 'gx');
    
    set(S1, 'EdgeColor', 'none');
    
    %% make pretty
    box on;
    axis equal tight xy;
    caxis([-1 1]);
    %ylim([-1 1]*H/2);
    %xlim([-1 1]*L/2);
    colormap(cmap);
    cb=colorbar;
    xlabel('$x/h$', 'interpreter', 'latex', 'fontsize', font_size);
    ylabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
    set(gca, 'TickLabelInterpreter', 'latex', 'Fontsize', font_size);
    set(cb, 'TickLabelInterpreter', 'latex', 'Fontsize', font_size);
    title(cb, '$R_{uu}(\mathbf{x},\mathbf{x}'')$', 'interpreter', 'latex', 'fontsize', font_size);
end

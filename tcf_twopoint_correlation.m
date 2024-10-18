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
correl_pat      = '%s/%s_correlation_lag%06d.mat';
font_size       = 20;

delta_iter_range= 0;
x3range         = 97+(-16:16);    % range of data points to use in x3 direction
t_range         = [50000 59750];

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

% define size of grid for two point correlation
n_x1p           = simsize(1);
n_x1            = simsize(1);
n_x2            = simsize(2);
n_x3            = length(x3range);
x1prime         = x1mesh;
x1vec           = x1mesh;
x2vec           = mod(fftshift(x2mesh+L/2), L)-L/2;
x3vec           = mod(fftshift(x3mesh+W/2), W)-W/2;
x3vec           = x3vec(x3range);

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
Rij_mean    = zeros([n_x1p n_x1 n_x2 n_x3 3 3]);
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
    
    %% accumulate for each slice
    for ix1prime = 1 : simsize(1)
        fprintf('.');
        %fprintf('x1''(%d) = %0.3f/h\n', ix1prime, x1mesh(ix1prime));
        parfor ix1 = 1 : simsize(1)
            %% get slice of velocity field
            ui_slice_x1p    = reshape(ui(ix1prime,:,:,:), [simsize(2:3) 3 1]);
            vi_slice_x1     = reshape(vi(ix1,:,:,:), [simsize(2:3) 1 3]);

            %% find cross-correlation x2 and x3 directions
            uhat_x1p        = fft(fft(ui_slice_x1p, [], 2), [], 1);
            vhat_x1         = fft(fft(vi_slice_x1 , [], 2), [], 1);
            Rij_hat         = conj(uhat_x1p) .* vhat_x1;
            Rij             = ifft(ifft(Rij_hat, [], 2), [], 1, 'symmetric');
            % rescale
            Rij             = Rij / (simsize(2)*simsize(3));
            % shift
            Rij             = fftshift(fftshift(Rij, 1), 2);

            %% truncate
            Rij_mean(ix1prime,ix1,:,:,:,:) = ...
                Rij_mean(ix1prime,ix1,:,:,:,:) ...
              + shiftdim(Rij(:,x3range,:,:), -2) / n_tstep;
        end
    end
    
    fprintf('\nt=%d took %0.0f s\n', tload, toc);
end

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
for c = 1 : 3
    legstr=sprintf('$u_%d$', c);
    plot(x1mesh, ui_var(:,c)/u_tau^2, '-', 'DisplayName', legstr)
    hold on;
    plot(x1mesh, ui_var2(:,c)/u_tau^2, '.', 'HandleVisibility', 'off');
end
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
    ylim([-1 1]*H/2);
    xlim([-1 1]*L/2);
    colormap(cmap);
    cb=colorbar;
    xlabel('$x/h$', 'interpreter', 'latex', 'fontsize', font_size);
    ylabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
    set(gca, 'TickLabelInterpreter', 'latex', 'Fontsize', font_size);
    set(cb, 'TickLabelInterpreter', 'latex', 'Fontsize', font_size);
    title(cb, '$R_{uu}(\mathbf{x},\mathbf{x}'')$', 'interpreter', 'latex', 'fontsize', font_size);
end

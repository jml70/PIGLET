%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% compute the two-point correlation function
%   Rij(x,x') = <u_i(x) u_j(x')> 
% for turbulent channel flow based on DNS snapshots from shenfun
% also compute the two point correlation function
%   Aij(x,x') = <a_i(x) a_j(x')>
% where a(x) is the convective acceleration
%   a_i(x) = u_j(x) d/dx_j u_i(x)
addpath([pwd '/../shenfun']);
addpath([pwd '/../misc']);
makepath;

%% input parameters
src_dir         = 'L:\shenfun\Re180\';
simname         = 'Re180_128_192_192';  
sim_pat         = '%s/%s.h5';
vel_pat         = '%s/%s_U.h5';
correl_pat      = '%s/%s_resolvent_correlation.mat';
font_size       = 20;

k2skip          = 1; % factor by which to downsample in k2 direction
k3skip          = 1; % factor by which to downsample in k3 direction

t_range         = [50000 60000];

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
tstep           = tstep(1:1:end);% truncate
n_tstep         = length(tstep);
t               = dt*tstep;

fprintf('velocity data available at t=%d .. %d\n', tstep([1 end]));

%% load velocity field and mesh
vel_file        = sprintf(vel_pat, src_dir, simname);
[x1vec,x2vec,x3vec] = shenfun_read_mesh(vel_file);
x2vec=x2vec(1:3:end);
x3vec=x3vec(1:3:end);
simsize         = [length(x1vec) length(x2vec) length(x3vec)];

% grid spacing
dx2             = mean(diff(x2vec));
dx3             = mean(diff(x3vec));
[x1m,x2m,x3m]   = ndgrid(x1vec, x2vec, x3vec);

% define wavenumber axis
k2vec_full      = [0:simsize(2)/2-1, -simsize(2)/2:-1] / simsize(2) * 2*pi / dx2;
k3vec_full      = [0:simsize(3)/2-1, -simsize(3)/2:-1] / simsize(3) * 2*pi / dx3;
% cut down wavenumber resolution by specified factor
ik2             = 1 : k2skip : simsize(2);
ik3             = 1 : k3skip : simsize(3);
k2vec           = k2vec_full(ik2);
k3vec           = k3vec_full(ik3);
n_k2            = length(ik2);
n_k3            = length(ik3);

% define size of grid for two point correlation
n_x1p           = simsize(1);
n_x1            = simsize(1);
n_r2            = n_k2;
n_r3            = n_k3;
r2vec           = (-n_r2/2 : n_r2/2-1) * dx2;
r3vec           = (-n_r3/2 : n_r3/2-1) * dx3;

%% define Chebyshev polynomial operator
[x1cheb,Dx1]    = chebdiff(n_x1-1);
assert(norm(x1cheb - x1vec) < 1e-12, 'Chebyshev-Gauss points did not match')

%% iterate over velocity fields to evaluate mean
fprintf('evaluating mean velocity profile...\n');
ui_mean     = zeros([simsize(1) 3]);
ui_var      = zeros([simsize(1) 3]);

for n = 1 : n_tstep
    %% load velocity
    fprintf('[%04d/%04d] loading velocity...\n', n, n_tstep);
    tload   = tstep(n);
    ui      = shenfun_read_velocity(vel_file, tload);
    ui=ui(:,1:3:end,1:3:end,:);

    %% save
    ui_mean = ui_mean + squeeze(mean(ui   , [2 3])) / n_tstep;
    ui_var  = ui_var  + squeeze(mean(ui.^2, [2 3])) / n_tstep;
end
ui_var      = ui_var - ui_mean.^2;

%% iterate to build correlation function
fprintf('evaluating velocity correlation function...\n');
Rij_cospectrum  = zeros([n_x1 3 n_x1 3 n_k2 n_k3], 'single');
Aij_cospectrum  = zeros([n_x1 3 n_x1 3 n_k2 n_k3], 'single');

ai_mean         = zeros([simsize(1) 3]);
ai_var          = zeros([simsize(1) 3]);
if exist('ai_mean0','var') == 0
    ai_mean0    = zeros([simsize(1) 3]);
    warning('starting with zero initial guess of mean acceleration')
end

for n = 1 : n_tstep
    %% load velocity at t1
    tload   = tstep(n);
    tic;
    fprintf('[%04d/%04d] loading velocity at t=%d...\n', n, n_tstep, tload);
    ui      = shenfun_read_velocity(vel_file, tload);
    ui=ui(:,1:3:end,1:3:end,:);
    % convert to single precision
    ui      = single(ui);
    % Reynolds decomposition
    ui      = ui - reshape(ui_mean, [simsize(1) 1 1 3]);
    
    %% compute acceleration 
    % evaluate gradients with spectral accuracy
    % Chebyshev differentiation matrix for x1 gradient
    dudx1   = pagemtimes(Dx1, ui);
    % Fourier transform for x2, x3 gradients
    dudx2   = ifft(fft(ui,[],2) .* 1i .* reshape(k2vec_full, [1 simsize(2) 1 1]), [], 2, 'symmetric');
    dudx3   = ifft(fft(ui,[],3) .* 1i .* reshape(k3vec_full, [1 1 simsize(3) 1]), [], 3, 'symmetric');
    % evaluate inner product u_j d/dx_j u_i
    ai      = ui(:,:,:,1) .* dudx1 ...
            + ui(:,:,:,2) .* dudx2 ...
            + ui(:,:,:,3) .* dudx3;
    
    %% evaluate contribution to mean
    ai_mean = ai_mean + squeeze(mean(ai   , [2 3])) / n_tstep;
    % evaluate fluctuation
    ai      = ai - reshape(ai_mean0, [simsize(1) 1 1 3]);
    % compute single point statistics of accn
    ai_var  = ai_var  + squeeze(mean(ai.^2, [2 3])) / n_tstep;
    
    %% accumulate cospectrum
    % Fourier transform over x2, x3 directions
    ui_ft   = fft(fft(ui, [], 3), [], 2);
    ai_ft   = fft(fft(ai, [], 3), [], 2);

    % truncate Fourier modes
    ui_ft   = ui_ft(:, ik2, ik3, :);
    ai_ft   = ai_ft(:, ik2, ik3, :);

    % reshape to n_x1 3 n_x1 3 n_k2 n_k3
    ui_ft   = permute(ui_ft, [1 4 5 6 2 3]); % n_x1 3 1 1 n_k2 n_k3
    ai_ft   = permute(ai_ft, [1 4 5 6 2 3]);

    Rij_cospectrum = Rij_cospectrum + conj(ui_ft).*permute(ui_ft,[3 4 1 2 5 6]) / n_tstep;
    Aij_cospectrum = Aij_cospectrum + conj(ai_ft).*permute(ai_ft,[3 4 1 2 5 6]) / n_tstep;
    fprintf('took %0.3fs\n', toc);
end

% compensate for change in fourier normalisation
Rij_cospectrum  = Rij_cospectrum / prod(simsize(2:3));%^2 * n_k2 * n_k3;
Aij_cospectrum  = Aij_cospectrum / prod(simsize(2:3));%^2 * n_k2 * n_k3;


%% ensure mirror symmetry in plane x1=0
% under the mirror symmetry transformation in x1=0
%   x1 -> -x1, x2 -> x2, x3 -> x3
%   u -> -u, v -> v, w -> w
% hence
%   Rij(x1', x1, kx2, kx3) = Rij(-x1', -x1, kx2, kx3)
%       for (i,j) = (1,1), (2,2), (3,3), (2,3), (3,2)
% and
%   Rij(x1', x1, kx2, kx3) = -Rij(-x1', -x1, kx2, kx3)
%       for (i,j) = (1,2), (2,1), (1,3), (3,1)
fprintf('enforcing mirror symmetry in x1=0...\n');

ik1m = simsize(1) : - 1 : 1;
for i = 1 : 3
    for j = 1 : 3
        flipsign        = (1 - 2*(i==1)) * (1 - 2*(j==1));
        Rij_cospectrum(:,i,:,j,:,:) = 1/2 * (Rij_cospectrum(:,i,:,j,:,:) + flipsign * Rij_cospectrum(ik1m,i,ik1m,j,:,:));
        %Aij_cospectrum(:,i,:,j,:,:) = 1/2 * (Aij_cospectrum(:,i,:,j,:,:) + flipsign * Aij_cospectrum(ik1m,i,ik1m,j,:,:));
    end
end
% single point variance is also symmetric in x1=0 plane
ui_mean = 1/2*(ui_mean + flip(ui_mean,1).*[-1 1 1]);
ui_var  = 1/2*(ui_var  + flip(ui_var ,1));
ai_mean = 1/2*(ai_mean + flip(ai_mean,1).*[-1 1 1]);
ai_var  = 1/2*(ai_var  + flip(ai_var ,1));


%% ensure mirror symmetry in plane x3=0
% under the mirror symmetry transformation in x3=0
%   x1 -> x1, x2 -> x2, x3 -> -x3
%   x1 -> x1, k2 -> k2, k3 -> -k3
%    u -> u ,  v -> v ,  w -> -w
% hence:
%   Rij(x1', x1, kx2, kx3) = Rij(x1', x1, kx2, -kx3)
%       for (i,j) = (1,1), (2,2), (3,3), (1,2), (2,1)
% and
%   Rij(x1', x1, kx2, kx3) =-Rij(x1', x1, kx2, -kx3)
%       for (i,j) = (1,3), (3,1), (2,3), (3,2)
fprintf('enforcing mirror symmetry in x3=0...\n');
ik3p            = 1 : n_k3;
ik3m            = [1 n_k3:-1:2];
for i = 1 : 3
    for j = 1 : 3
        flipsign        = (1 - 2*(i==3)) * (1 - 2*(j==3));
        Rij_cospectrum(:,i,:,j,:,ik3p)  = 1/2*(Rij_cospectrum(:,i,:,j,:,ik3p) + flipsign * Rij_cospectrum(:,i,:,j,:,ik3m));
        %Aij_cospectrum(:,i,:,j,:,ik3p)  = 1/2*(Aij_cospectrum(:,i,:,j,:,ik3p) + flipsign * Aij_cospectrum(:,i,:,j,:,ik3m));
    end
end

% wall normal, spanwise velocity is zero
ui_mean(:,[1 3])=0;
% spanwise acceleration is zero
ai_mean(:,3)=0;

%% update initial guess of mean acceleration
ai_mean0    = ai_mean;

%% inverse transform 
Rij_mean    = ifft(ifft(Rij_cospectrum,[],5),[],6, 'symmetric');
Aij_mean    = ifft(ifft(Aij_cospectrum,[],5),[],6, 'symmetric');
% fourier shift
Rij_mean    = fftshift(fftshift(Rij_mean,5),6);
Aij_mean    = fftshift(fftshift(Aij_mean,5),6);

%% extract velocity variance from cross-correlation
ui_var2 = zeros(simsize(1), 3);
ai_var2 = zeros(simsize(1), 3);
for ix1 = 1 : n_x1p
    for c = 1 : 3
        ui_var2(ix1,c) = Rij_mean(ix1, c, ix1, c, r2vec==0, r3vec==0);
        ai_var2(ix1,c) = Aij_mean(ix1, c, ix1, c, r2vec==0, r3vec==0);
    end
end
fprintf('difference between autocorrelation variance and explicit variance:\n');
disp(norm(ui_var-ui_var2));
disp(norm(ai_var-ai_var2));

%% plot velocity variance
figure(1);
clf;
cmap=colororder;
for c = 1 : 3
    legstr=sprintf('$\\langle u_%d^2 \\rangle$ direct', c);
    plot(x1vec, ui_var(:,c)/u_tau^2, '-', 'DisplayName', legstr, 'color', cmap(c,:))
    hold on;
    legstr=sprintf('$\\langle u_%d^2 \\rangle$', c);
    plot(x1vec, ui_var2(:,c)/u_tau^2, '.', 'color', cmap(c,:), 'HandleVisibility', 'off');
end
set(legend,'location','north','interpreter','latex')
xlabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$\langle u_i^2 \rangle^+$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca, 'TickLabelInterpreter', 'latex', 'Fontsize', font_size);

%% plot acceleration variance
figure(2);
clf;
cmap=colororder;
for c = 1 : 3
    legstr=sprintf('$\\langle a_%d^2 \\rangle$ direct', c);
    plot(x1vec, ai_var(:,c), '-', 'DisplayName', legstr, 'color', cmap(c,:))
    hold on;
    legstr=sprintf('$\\langle u_%d^2 \\rangle$', c);
    plot(x1vec, ai_var2(:,c), '.', 'color', cmap(c,:), 'HandleVisibility', 'off');
end
set(legend,'location','north','interpreter','latex')
xlabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$\langle a_i^2 \rangle^+$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca, 'TickLabelInterpreter', 'latex', 'Fontsize', font_size);

%% plot velocity covariance at x2=x3=0
figure(3);
clf;
layout=tiledlayout(2,3,'TileSpacing','compact','Padding','compact');
for i = 1 : 3
    for j = i : 3
        nexttile;
        Rij0 = squeeze(Rij_mean(:,i,:,j,r2vec==0,r3vec==0));
        pcolor(x1vec, x1vec, Rij0/flow.u_tau^2, 'EdgeColor', 'none');
        axis equal tight xy;
        xlim([-1 1]);
        ylim([-1 1]);
        set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
        xlabel('$x_1/h$','interpreter','latex','fontsize',font_size);
        ylabel('$x_1''/h$','interpreter','latex','fontsize',font_size);
        titstr=sprintf('$R_{%d%d}$',i,j);
        title(titstr,'interpreter','latex','fontsize',font_size);
        colormap redblue;
        if i == 2 && j == 2
            caxis([-1 1]*8);
        else
            caxis([-1 1]*1);
        end
        cb=colorbar;
    end
end

%% plot acceleration covariance at x2=x3=0
figure(4);
clf;
layout=tiledlayout(2,3,'TileSpacing','compact','Padding','compact');
for i = 1 : 3
    for j = i : 3
        nexttile;
        Aij0 = squeeze(Aij_mean(:,i,:,j,r2vec==0,r3vec==0));
        pcolor(x1vec, x1vec, Aij0/flow.u_tau^2, 'EdgeColor', 'none');
        axis equal tight xy;
        xlim([-1 1]);
        ylim([-1 1]);
        set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
        xlabel('$x_1/h$','interpreter','latex','fontsize',font_size);
        ylabel('$x_1''/h$','interpreter','latex','fontsize',font_size);
        titstr=sprintf('$A_{%d%d}$',i,j);
        title(titstr,'interpreter','latex','fontsize',font_size);
        colormap redblue;
        if i == 2 && j == 2
            %caxis([-1 1]*8);
        else
            %caxis([-1 1]*1);
        end
        cb=colorbar;
    end
end

%% check definite condition
fprintf('solving for eigenvalues...\n');
Rij_mineig  = zeros(n_k2,n_k3);
for k2idx = 1 : n_k2
    for k3idx = 1 : n_k3
        R       = Rij_cospectrum(:,:,:,:,k2idx,k3idx);
        R       = reshape(R, n_x1*3, n_x1*3);
        R       = 1/2*(R+R');
        lambda  = eig(R);
        Rij_mineig(k2idx,k3idx) = min(lambda);
    end
end
fprintf('minimum eigenvalue: %g\n', min(Rij_mineig(:)));

%% save to file
% correl_file = sprintf(correl_pat, src_dir, simname, delta_iter);
% fprintf('saving to %s...\n', correl_file);
% save(correl_file, ...
%     'src_dir', 'simname', 'vel_pat', ...
%     'dt', 't', 'tstep', 'n_tstep', 'delta_iter', ...
%     'x1vec', 'x2vec', 'x3vec', 'simsize', 'domain', ...
%     'n_x1p', 'n_x1', 'n_x2', 'n_x3', ...
%     'x1prime', 'x1vec', 'x2vec', 'x3vec', ...
%     'ui_mean', 'ui_var', ...
%     'Rij_cospectrum', ...
%     '-v7.3');
% fprintf('done\n');


%% plot velocity autocorrelation function
figure(5);
clf;
ix1_range   = [16 128-16];% [8 16 32 64];
n_tiles     = length(ix1_range);
ix2         = simsize(2)/2;
layout      = tiledlayout(2,1, 'TileSpacing', 'compact', 'Padding', 'compact');
cmap        = jet;
c=2;

for ix1 = ix1_range
    %% normalise cross-correlation function
    ix3 = find(r3vec==0);
    Ruu = squeeze(Rij_mean(ix1,c,:,c,:,ix3)) / flow.u_tau^2;% ./ sqrt(ui_var(:,c) .* ui_var(ix1,c));
    Ruu_max=max(Ruu,[],'all');
    [i1max,i2max,~] = find(Ruu == Ruu_max);
    fprintf('Ruu = %f at ix1=%d, ix2=%d\n', Ruu_max, i1max, i2max);

    %% draw correlation plane 
    nexttile; 
    S1 = pcolor(r2vec, x1vec, Ruu) ;
    hold on;
    %quiver(x2mesh, x1mesh, ...
    %    circshift(Rij_mean(:,:,ix1,2,1), ix2-1, 2), ...
    %    circshift(Rij_mean(:,:,ix1,1,1), ix2-1, 2), 'k');
    plot(r2vec(i2max), x1vec(i1max), 'go');
    plot(0, x1vec(ix1), 'gx');
    
    set(S1, 'EdgeColor', 'none');
    
    %% make pretty
    box on;
    axis equal tight xy;
    %caxis([-1 1]);
    ylim([-1 1]);
    %xlim([-1 1]*L/2);
    colormap(cmap);
    cb=colorbar;
    xlabel('$x/h$', 'interpreter', 'latex', 'fontsize', font_size);
    ylabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
    set(gca, 'TickLabelInterpreter', 'latex', 'Fontsize', font_size);
    set(cb, 'TickLabelInterpreter', 'latex', 'Fontsize', font_size);
    title(cb, '$R_{uu}(\mathbf{x},\mathbf{x}'')$', 'interpreter', 'latex', 'fontsize', font_size);
end

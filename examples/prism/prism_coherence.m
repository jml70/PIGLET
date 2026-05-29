%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
% evaluate temporal coherence of flow fields 

addpath([pwd '/../..']);
addpath([pwd '/../../../misc']);
makepath;
%% input parameters
% bins for z-score statistics
n_z_bins            = 200;
z_score_max         = 10;

src_dir             = 'L:\ptvdata\SquarePrism\';

recon_pat           = '%s/%s/t%05d-nonlin.mat';
stat_pat            = '%s/%s/coherence-nonlin.mat';

dset0               = 'DS10_FP10/120L25/epoch5';
dset1               = 'DS10_FP11/120L25/epoch5';
sample_range        = 1:120;

fig_offset          = 20;
font_size           = 20;

%% create flow object
flow.U0             = 150; % freestream velocity, mm/s
flow.nu             = 1; % kinematic viscosity, mm^2/s
flow.H              = 50; % prism height, mm

%% statistics 
stat_file           = sprintf(stat_pat, src_dir, dset0);
fprintf('statistics will be saved to %s\n', stat_file);

%% load prototype reconstruction
recon_file0      = sprintf(recon_pat, src_dir, dset0, sample_range(1));
fprintf('loading prototype %s\n', recon_file0);
ds0              = load(recon_file0);
% grid
x1vec           = ds0.x1vec;
x2vec           = ds0.x2vec;
x3vec           = ds0.x3vec;
domain          = ds0.domain;
domain_lim      = ds0.domain_lim;
n_grid          = [length(x1vec) length(x2vec) length(x3vec)];
dx1             = mean(diff(x1vec));
dx2             = mean(diff(x2vec));
dx3             = mean(diff(x3vec));
[x1m,x2m,x3m]   = ndgrid(x1vec, x2vec, x3vec);

mm_per_vx       = ds0.domain(1) / ds0.domain_vx(1);

%% check for existence
n_samples       = length(sample_range);

%% iterate over timesteps
omega0_mean     = zeros([3 n_grid]);
omega1_mean     = zeros([3 n_grid]);
omega0_var      = zeros([3 n_grid]);
omega1_var      = zeros([3 n_grid]);
omega01_var     = zeros([3 n_grid]);
n_p_mean        = 0;
delta_var       = zeros([3 n_grid]);

p0_mean         = zeros(n_grid);
p1_mean         = zeros(n_grid);
deltap_var      = zeros(n_grid);
p0_var          = zeros(n_grid);
p1_var          = zeros(n_grid);
p01_var         = zeros(n_grid);


for sidx = 1 : n_samples
    %% load reconstruction from file
    recon_file0= sprintf(recon_pat, src_dir, dset0, sample_range(sidx));
    recon_file1= sprintf(recon_pat, src_dir, dset1, sample_range(sidx));
    fprintf('loading:\n');
    fprintf('   %s\n', recon_file0);
    ds0         = load(recon_file0);
    fprintf('   %s\n', recon_file1);
    ds1         = load(recon_file1);

    % measure pressure relative to point on edge of domain
    if ~isfield(ds0, 'p_recon')
        ds0.p_recon = nan(n_grid);
        ds1.p_recon = nan(n_grid);
    end
    ds0.p_recon = ds0.p_recon - mean(ds0.p_recon,'all');%ds0.p_recon(1, 1, 1);
    ds1.p_recon = ds1.p_recon - mean(ds1.p_recon,'all');%ds1.p_recon(1, 1, 1);
    
    %% evaluate vorticity field
    V0               = struct('winCtrsX', ds0.x1vec, 'winCtrsY', ds0.x2vec, 'winCtrsZ', ds0.x3vec, ...
            'ux', ds0.ui_recon(:,:,:,1), 'uy', ds0.ui_recon(:,:,:,2), 'uz', ds0.ui_recon(:,:,:,3)); 
    V1              = struct('winCtrsX', ds1.x1vec, 'winCtrsY', ds1.x2vec, 'winCtrsZ', ds1.x3vec, ...
            'ux', ds1.ui_recon(:,:,:,1), 'uy', ds1.ui_recon(:,:,:,2), 'uz', ds1.ui_recon(:,:,:,3)); 
    V0              = gradient_fun(V0, @gradient_o2, {'QA', 'QW'});
    V1              = gradient_fun(V1, @gradient_o2, {'QA', 'QW'});

    %% compute mean-square vorticity field
    delta           = V1.omega - V0.omega;
    omega0_mean     = omega0_mean + V0.omega / n_samples;
    omega1_mean     = omega1_mean + V1.omega / n_samples;
    omega0_var      = omega0_var  + V0.omega.^2 / n_samples;
    omega1_var      = omega1_var  + V1.omega.^2 / n_samples;
    delta_var       = delta_var   + delta.^2/n_samples;
    omega01_var     = omega01_var + V0.omega.*V1.omega / n_samples;
    n_p_mean        = n_p_mean + ds0.np / n_samples;

    %% compute pressure variation
    deltap          = ds1.p_recon - ds0.p_recon;
    p0_mean         = p0_mean     + ds0.p_recon    / n_samples;
    p1_mean         = p1_mean     + ds1.p_recon    / n_samples;
    p0_var          = p0_var      + ds0.p_recon.^2 / n_samples;
    p1_var          = p1_var      + ds1.p_recon.^2 / n_samples;
    p01_var         = p01_var     + ds0.p_recon .* ds1.p_recon / n_samples;
    deltap_var      = deltap_var  + deltap.^2 / n_samples;
end

% 
rho_p_mean      = n_p_mean / prod(ds0.domain);
% get enstrophy from sum of squares
enst0_mean      = squeeze(sum(omega0_var,1));
enst1_mean      = squeeze(sum(omega1_var,1));
enst_mean       = 1/2*(enst0_mean+enst1_mean);

% finish averaging
omega0_var      = omega0_var - omega0_mean.^2;
omega1_var      = omega1_var - omega1_mean.^2;
omega01_var     = omega01_var- omega0_mean .* omega1_mean;
omega_R01       = omega01_var ./ sqrt(omega0_var .* omega1_var);
% pressure fluctuations and coherence
p0_var          = p0_var - p0_mean.^2;
p1_var          = p1_var - p1_mean.^2;
p01_var         = p01_var - p0_mean .* p1_mean;
p_R01           = p01_var ./ sqrt(p0_var .* p1_var);

% correlation 
omega0_var_vavg = mean(omega0_var,[2 3 4]);
omega1_var_vavg = mean(omega1_var,[2 3 4]);
omega01_var_vavg= mean(omega01_var,[2 3 4]);
omega_R01_vavg  = omega01_var_vavg ./ sqrt(omega0_var_vavg .* omega1_var_vavg);
enst_R01_vavg   = sum(omega01_var_vavg) ./ sqrt(sum(omega0_var_vavg) * sum(omega1_var_vavg));
enst0_xy        = squeeze(mean(sum(omega0_var,1), 4));
enst1_xy        = squeeze(mean(sum(omega1_var,1), 4));
enst_R01_xy     = squeeze(mean(sum(omega01_var,1), 4)) ./ sqrt(enst0_xy.*enst1_xy);

% average difference
delta_var_vavg  = mean(delta_var,[2 3 4]);
omega_var_vavg = 1/2*(omega0_var_vavg + omega1_var_vavg);
enst0_vavg      = mean(enst0_mean,'all');
enst1_vavg      = mean(enst1_mean,'all');
enst_vavg       = 1/2*(enst0_vavg + enst1_vavg);
delta_vavg      = sum(delta_var_vavg);

%% save
fprintf('saving to %s\n', stat_file);
save(stat_file, ...
    'src_dir', 'recon_pat', 'n_samples', 'sample_range', 'dset0', 'dset1', ...
    'domain_lim', 'domain', 'flow', 'ds0', 'ds1', ...
    'x1vec', 'x2vec', 'x3vec', 'x1m', 'x2m', 'x3m', 'n_grid', ...
    'n_p_mean', 'rho_p_mean', ...
    'p0_mean', 'p1_mean', 'p0_var', 'p1_var', 'p01_var', 'deltap_var', ...
    'omega0_mean', 'omega1_mean', 'omega0_var', 'omega1_var', 'omega01_var', ...
    'enst0_mean', 'enst1_mean', 'enst_mean', 'delta_var', ...
    'enst0_vavg', 'enst1_vavg', 'enst_vavg', 'delta_vavg', 'delta_var_vavg', ...
    'omega0_var_vavg', 'omega1_var_vavg', 'omega01_var_vavg', 'omega_var_vavg');
fprintf('done\n');


%% report
fprintf('%s,%s,%0.1f,%0.3e,%0.3f,%0.3f,%0.3f,%0.3f\n', dset0, dset1, n_p_mean, rho_p_mean, omega_R01_vavg, enst_R01_vavg);
fprintf('<w0^2>: %0.3f\n', sum(omega0_var_vavg));
fprintf('<w1^2>: %0.3f\n', sum(omega1_var_vavg));
fprintf('<w ^2>: %0.3f\n', sum(omega_var_vavg));
fprintf('<dw^2>: %0.3f = %0.3f <w^2>\n', sum(delta_var_vavg), sum(delta_var_vavg)/sum(omega_var_vavg));

%% show 
figure(fig_offset+2);
clf;
%bg = squeeze(omega_R01(3,:,:,16));
bg = p_R01(:,:,5);
clevel = -1:.05:1;
%P = pcolor(x2vec/flow.H, x1vec/flow.H, bg, 'FaceColor', 'interp', 'EdgeColor', 'none');
%hold on;
h = contourf(x2vec/flow.H, x1vec/flow.H,bg, clevel, 'k');
axis equal tight xy;
xlabel('$x_2/H$','interpreter','latex','fontsize',font_size);
ylabel('$x_1/H$','interpreter','latex','fontsize',font_size);
set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
clim([0 1]);
cmap=brewermap(64,'PuBu');
colormap(cmap);
cb=colorbar;
set(cb,'ticklabelinterpreter','latex','fontsize',font_size);
title(recon_file0)
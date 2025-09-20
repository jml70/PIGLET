%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
% perform Kriging reconstruction of turbulent channel flow
addpath([pwd '/../shenfun']);
addpath([pwd '/../misc']);
makepath;

%% input parameters
src_dir         = 'L:\ptvdata\SquarePrism\ds10\';
correl_pat      = '%s/120/epoch0/GPModel.mat';
input_pat       = '%s/t%05d.mat';
sample_range    = 1 : 120;
u_noise_var     = .25*[100; 100; 400];%(150*0.02)^2*[1; 1; 2];  % estimated noise variance, mm^2/s^2
H               = 50; % prism height, mm
sigma_rbf       = [10 10 10];   % characteristic width of Gaussian blob model
%model_resolution= [36 32 8]; % number of wavenumber modes / splines
model_resolution= [25 17 5]; % for ds10 case, kmax l ~= 2.41

b_solenoidal    = true;
b_noslip        = false;
b_mask_inducing_points=false; % mask inducing points?

%% create flow object
flow.U0         = 150; % freestream velocity, mm/s
flow.nu         = 1; % kinematic viscosity, mm^2/s
flow.H          = H; % prism height, mm

%% start parallel pool
pool            = gcp('nocreate');
if isempty(pool)
    pool        = parpool('Threads');
end

%% domain for two point correlation
input_file      = sprintf(input_pat, src_dir, sample_range(1));
fprintf('loading prototype particle cloud from %s\n', input_file);
ds              = load(input_file);

rho_p           = ds.np / prod(ds.domain);
ell_p           = rho_p^(-1/3);% mean particle spacing, mm
k_cut           = pi / ell_p;
dx_cut          = pi/k_cut;

fprintf('measurement domain:\n');
fprintf('   %5d x %5d x %5d voxel\n', ds.domain_vx);
fprintf('   %5.1f x %5.1f x %5.1f mm\n', ds.domain);
fprintf('   dt = %0.2f ms\n', 1e3*ds.dt);
fprintf('particle concentration:\n')
fprintf('   %d particles\n', ds.np);
fprintf('   mean particle spacing   = %0.2f mm\n', ell_p);
fprintf('   cutoff wavenumber k_max = %0.2f mm^{-1}\n', k_cut);
fprintf('   cutoff grid spacing dx_min = %0.2f mm\n', dx_cut);

% define linearly spaced grid
domain_lim      = ds.domain_lim;
x1model         = linspace(domain_lim(1,1), domain_lim(2,1), model_resolution(1));
x2model         = linspace(domain_lim(1,2), domain_lim(2,2), model_resolution(2));
x3model         = linspace(domain_lim(1,3), domain_lim(2,3), model_resolution(3));
% reconstruction grid
% specify the reconstruction grid here to match VIC+ grid
x1vec           = (0:32:ds.domain_vx(1)) /ds.domain_vx(1) * ds.domain(1) + ds.domain_lim(1,1);
x2vec           = (16:32:ds.domain_vx(2)) /ds.domain_vx(2) * ds.domain(2) + ds.domain_lim(1,2);
x3vec           = (0:32:ds.domain_vx(3)) /ds.domain_vx(3) * ds.domain(3) + ds.domain_lim(1,3);
recon_resolution= [length(x1vec) length(x2vec) length(x3vec)];

dx              = [diff(x1vec(1:2)) diff(x2vec(1:2)) diff(x3vec(1:2))];

% create two point correlation object
correlation     = GPChannelFlowCorrelation(x1model, x2model, x3model, []);
% specify kinematic viscosity
correlation.nu  = flow.nu;
% reset training data
correlation.resetKernelTrainingData(0);
correlation.modelEpoch = 0;
% manually specify noise variance
correlation.addNoiseTrainingData({[0;0;0]}, {[1;1;1].*sqrt(u_noise_var(:))});
correlation.noiseVariance = u_noise_var;
% specify nufft tolerance
correlation.nufft_tolerance= 1e-7;

%% report
fprintf('------------------------------------------------------------------\n');
fprintf('reconstruction:\n')
fprintf('   domain        %6.1f x %6.1f x %6.1f mm\n', ds.domain);
fprintf('            from %6.1f   %6.1f   %6.1f mm\n', ds.domain_lim(1,:));
fprintf('             to  %6.1f   %6.1f   %6.1f mm\n', ds.domain_lim(2,:));
fprintf('   resolution    %6d x %6d x %6d vectors\n', recon_resolution);
fprintf('   spacing       %6.2f x %6.2f x %6.2f mm\n', dx);
fprintf('model:\n');
fprintf('   domain        %.1f x %.1f x %.1f mm\n', correlation.domain);
fprintf('                 %.3f x %.3f x %.3f input domain size\n', ...
    correlation.domain./ds.domain);
fprintf('   %d splines in x1 direction\n', correlation.n_basis);
fprintf('   %2d modes in x2, k2max ell_p = %0.2f\n', correlation.n_k2, max(correlation.k2vec) * ell_p);
fprintf('   %2d modes in x3, k3max ell_p = %0.2f\n', correlation.n_k3, max(correlation.k3vec) * ell_p);

if ds.domain(2) < correlation.domain(2)/2 || ds.domain(3) < correlation.domain(3)/2
    warning('domain size is smaller than correlation periodicity. unexpected results may occur');
end

%% initialise histogram data
x1bins  = e2b(x1model);
x2bins  = e2b(x2model);
x3bins  = e2b(x3model);
x1hist  = 0;
x2hist  = 0;
x3hist  = 0;
x1x2hist= 0;
x2x3hist= 0;
x1x3hist= 0;

%% add training data for mean flow field
fprintf('------------------------------------------------------------------\n');
fprintf('Training mean flow field:\n');
% iterate over subdomains
for s = sample_range
    %% load particle cloud
    t_add   = tic;
    fprintf('loading particle cloud %04d ...', s);
    input_file      = sprintf(input_pat, src_dir, s);
    ds              = load(input_file);
    
    %% check input data is within bounds
    for c = 1 : 3
        assert(all(ds.xp{1}(c,:) >= ds.domain_lim(1,c) & ds.xp{1}(c,:) <= ds.domain_lim(2,c)));
    end
    %% add to mean flow correlation
    correlation.addMeanTrainingData(ds.xp, ds.up);
    fprintf(' added %d particles in %0.3fs\n', length(ds.xp{1}), toc(t_add));

    %% also compute histogram of particles
    x1hist   = x1hist   + histcounts(ds.xp{1}(1,:), x1model);
    x2hist   = x2hist   + histcounts(ds.xp{1}(1,:), x1model);
    x3hist   = x3hist   + histcounts(ds.xp{1}(1,:), x1model);
    x1x2hist = x1x2hist + histcounts2(ds.xp{1}(1,:), ds.xp{1}(2,:), x1model, x2model);
    x1x3hist = x1x3hist + histcounts2(ds.xp{1}(1,:), ds.xp{1}(3,:), x1model, x3model);
    x2x3hist = x2x3hist + histcounts2(ds.xp{1}(2,:), ds.xp{1}(3,:), x2model, x3model);
end

%% evaluate fit to mean flow
lambdaU     = 1;
Ui_fit      = correlation.fitMeanFlow(lambdaU);
x1fine      = linspace(x1vec(1), x1vec(end), 1e3);
[~, Ui_fine]= correlation.reynolds([1;0;0]*x1fine, zeros(3,length(x1fine)));

%% plot fit
figure(1);
clf;

% mean flow
cmap = colororder;
for c = 1 : 3
    h = plot(x1fine, Ui_fine(c,:)/flow.U0, '-', 'color', cmap(c,:));
    hold on;
    plot(correlation.x1vec, Ui_fit(:,2)/flow.U0, 'o', 'color', cmap(c,:));
end
xlim(domain_lim(:,1));
xlabel('$x$ [mm]', 'interpreter', 'latex', 'fontsize', 20);
ylabel('$U/U_\infty$', 'interpreter', 'latex', 'fontsize', 20);
set(gca,'TickLabelInterpreter','latex', 'fontsize', 20);
pbaspect([4/3 1 1]);

%% plot histograms
figure(2);
clf;
layout = tiledlayout(2,2);

% 2D histogram x-y
nexttile;
imagesc(x1bins, x2bins, x1x2hist');
axis equal tight xy;
xlabel('$x$ [mm]', 'interpreter', 'latex', 'fontsize', 20);
ylabel('$y$ [mm]', 'interpreter', 'latex', 'fontsize', 20);
set(gca,'TickLabelInterpreter','latex', 'fontsize', 20);
colorbar;
clim([0 1].*clim)

% 2D histogram y-z
nexttile;
imagesc(x3bins, x2bins, x2x3hist);
axis equal tight xy;
xlabel('$z$ [mm]', 'interpreter', 'latex', 'fontsize', 20);
ylabel('$y$ [mm]', 'interpreter', 'latex', 'fontsize', 20);
set(gca,'TickLabelInterpreter','latex', 'fontsize', 20);
colormap jet;
colorbar;
clim([0 1].*clim)

% 2D histogram y-z
nexttile;
imagesc(x1bins, x3bins, x1x3hist');
axis equal tight xy;
xlabel('$x$ [mm]', 'interpreter', 'latex', 'fontsize', 20);
ylabel('$z$ [mm]', 'interpreter', 'latex', 'fontsize', 20);
set(gca,'TickLabelInterpreter','latex', 'fontsize', 20);
colormap jet;
colorbar;
clim([0 1].*clim)


% histogram
nexttile;
plot(x1bins, x1hist, '.-');
xlabel('$x$ [mm]', 'interpreter', 'latex', 'fontsize', 20);
xlim(domain_lim(:,1));

ylabel('Number of training data', 'interpreter', 'latex', 'fontsize', 20);
set(gca,'TickLabelInterpreter','latex', 'fontsize', 20);
pbaspect([4/3 1 1]);

%% add training data for variance
fprintf('------------------------------------------------------------------\n');
fprintf('Training variance:\n');
%% iterate over subdomains
for s = sample_range
    %% load particle cloud
    t_add   = tic;
    fprintf('loading particle cloud %04d ...', s);
    input_file      = sprintf(input_pat, src_dir, s);
    ds              = load(input_file);
    %% add to mean flow correlation
    correlation.addVarianceTrainingData(ds.xp, ds.up);
    fprintf(' added %d particles in %0.3fs\n', length(ds.xp{1}), toc(t_add));
end

%% fit variance
fprintf('Fitting variance...\n')
lambdaUU      = lambdaU^2;
UiUj_fit      = correlation.fitReynoldsStress(lambdaUU, 'ApplyBC', false, 'Symmetric', false);
UiUj_fine     = correlation.reynoldsStress([1;0;0]*x1fine);

%% plot fit of Reynolds stress
figure(2);
clf;
idx=1;
for i = 1 : 3
    for j = i : 3
        legstr=sprintf('$\\langle u_%d u_%d \\rangle$', i, j);
        plot(x1fine, UiUj_fine(:,i,j)/flow.U0^2, '.-', 'DisplayName', legstr, 'color', cmap(idx,:));
        hold on;
        
        %Rij = squeeze(Rij_grid(:,i,:,j,r2origin,r3origin));
        %plot(correlation.x1vec, diag(Rij)/flow.U0^2, 'o-', 'HandleVisibility', 'off', 'color', cmap((i-1)*3+j,:))
        idx=idx+1;
    end
end
set(legend,'location','northeast','interpreter','latex')
xlim(domain_lim(:,1));
xlabel('$x$', 'interpreter', 'latex', 'fontsize', 20);
ylabel('$\langle u_i u_j \rangle / U_\infty^2$', 'interpreter', 'latex', 'fontsize', 20);
set(gca,'TickLabelInterpreter','latex', 'fontsize', 20);
pbaspect([4/3 1 1]);


%% create initial guess
fprintf('creating initial guess for covariance model:\n');
fprintf('sigma = %g\n', sigma_rbf);
Rij_grid    = correlation.initialiseCovariance(sigma_rbf, 'Solenoidal', b_solenoidal, 'NoSlip', b_noslip);
r2origin    = correlation.r2vec==0;
r3origin    = correlation.r3vec==0;

%% save to file
correl_file = sprintf(correl_pat, src_dir);
correl_dir  = fileparts(correl_file);
mkdir(correl_dir);
fprintf('saving to %s\n', correl_file);
save(correl_file, ...
    'src_dir', 'flow', 'input_pat', ...
    'x1vec', 'x2vec', 'x3vec', ...
    'sample_range', ...
    'correlation', '-v7.3');
fprintf('done\n');


%% plot covariance model
figure(3);
clf;

for i = 1 : 3
    for j = i : 3
        nexttile;
        Rij = squeeze(Rij_grid(:,i,:,j,r2origin,r3origin))/flow.U0^2;
        imagesc(correlation.x1vec, correlation.x1vec, Rij);
        titstr=sprintf('$R_{%d%d}$',i,j);
        xlabel('$x/h$','Interpreter','latex');
        ylabel('$x''/h$','Interpreter','latex');
        title(titstr,'Interpreter','latex');
        set(gca,'fontsize',20,'ticklabelinterpreter','latex');
        axis equal tight xy;
        colorbar;
        %Ruu_max=floor(max(abs(UiUj_fine(:,i,j))) / flow.U0^2)+1;
        caxis([-1 1]*0.2);
        colormap(redblue)
    end
end

%% plot covariance model in x2-x3 plane
figure(4);
clf;
ix1p=8;

for i = 1 : 3
    for j = i : 3
        nexttile;
        Rij = squeeze(Rij_grid(ix1p,i,ix1p,j,:,:))/flow.U0^2;
        imagesc(correlation.r2vec/H, correlation.r3vec/H, Rij.');
        titstr=sprintf('$R_{%d%d}/U_0^2$',i,j);
        xlabel('$r_2/h$','Interpreter','latex');
        ylabel('$r_3/h$','Interpreter','latex');
        title(titstr,'Interpreter','latex');
        set(gca,'fontsize',20,'ticklabelinterpreter','latex');
        axis equal tight xy;
        colorbar;
        Ruu_max=floor(max(abs(UiUj_fine(:,i,j))) / flow.U0^2)+1;
        caxis([-1 1]*0.2);
        colormap(redblue)
    end
end
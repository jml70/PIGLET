%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Bootstrap a Gaussian process model for channel flow from
% velocity data sampled on particle tracks
%
% This script initialises a ChannelGP object, adds training data for
% mean flow and Reynolds stresses, fits the mean flow and variance, and
% creates an initial guess for the covariance model based on a Gaussian
% blob model.
%

addpath([pwd '/../../']);
makepath;

%% input parameters
src_dir         = 'L:\shenfun\Re180\';
model_pat       = '%s/downsample32x/noise1/72refactor/epoch0/ChannelGP.mat';
input_pat       = '%s/downsample32x/t%06d/s%04d-noise1.mat';
sample_range    = 1 : 72;
tstep_range     = 50e3;%50000 : 500 : 60000;
u_noise_var     = 1e-4;             % estimated noise variance
sigma_rbf       = [0.05 .2 .1];     % characteristic width of Gaussian blob model

%% start parallel pool
pool            = gcp('nocreate');
if isempty(pool)
    pool        = parpool('Threads');
end

%% domain for two point correlation
input_file      = sprintf(input_pat, src_dir, tstep_range(1), sample_range(1));
fprintf('loading prototype particle cloud from %s\n', input_file);
ds              = load(input_file);
flow            = ds.flow;

% define linearly spaced grid for x1 coordinate
resolution_factor=2;
x1vec           = linspace(-1,0,65);
%x1vec           = [-1 ds.x1ref(2:64) 0];
x1vec           = x1vec(1:resolution_factor:end);
x2vec           = ds.x2ref(1:resolution_factor:end);
x3vec           = ds.x3ref(1:resolution_factor:end);
xwall           = -1;

% create two point correlation object
gpmodel         = ChannelGP(x1vec, x2vec, x3vec, xwall);
% specify kinematic viscosity
gpmodel.nu      = flow.nu;
gpmodel.flow    = flow;
% reset training data
gpmodel.resetKernelTrainingData(0);
gpmodel.modelEpoch = 0;
% manually specify noise variance
gpmodel.noiseVariance = u_noise_var;

%% report
fprintf('    simulation domain is %.3f x %.3f x %.3f\n', ds.flow.domain);
fprintf('reconstruction domain is %.3f x %.3f x %.3f\n', ds.domain_lim);
fprintf('correlation domain is %.3f x %.3f x %.3f\n', gpmodel.domain);
fprintf('                    = %.3f x %.3f x %.3f input domain size\n', ...
    gpmodel.domain./ds.domain);

if ds.domain(2) < gpmodel.domain(2)/2 || ds.domain(3) < gpmodel.domain(3)/2
    warning('domain size is smaller than correlation periodicity. unexpected results may occur');
end

%% add training data for mean flow field
fprintf('------------------------------------------------------------------\n');
fprintf('Training mean flow field:\n');
for tstep = tstep_range
    %% iterate over subdomains
    for s = sample_range
        %% load particle cloud
        t_add   = tic;
        fprintf('loading particle cloud %2d at t=%d ...', s, tstep);
        input_file      = sprintf(input_pat, src_dir, tstep, s);
        ds              = load(input_file);
        %% differentiate tracks
        ds.up           = {    (ds.xp{2} - ds.xp{1})/(ds.t(2)-ds.t(1))};
        ds.xp           = {1/2*(ds.xp{2} + ds.xp{1})};
        %% add to mean flow correlation
        gpmodel.addMeanTrainingData(ds.xp{1}, ds.up{1});
        fprintf(' added %d particles in %0.3fs\n', length(ds.xp{1}), toc(t_add));
    end
end

%% evaluate fit to mean flow
lambdaU     = 1e-14;
Ui_fit      = gpmodel.fitMeanFlow(lambdaU);
x1fine      = linspace(-1, 0, 1e4);
[~, Ui_fine]= gpmodel.reynolds([1;0;0]*x1fine, zeros(3,length(x1fine)));

%% add training data for variance
fprintf('------------------------------------------------------------------\n');
fprintf('Training variance:\n');
for tstep = tstep_range
    %% iterate over subdomains
    for s = sample_range
        %% load particle cloud
        t_add   = tic;
        fprintf('loading particle cloud %2d at t=%d ...', s, tstep);
        input_file      = sprintf(input_pat, src_dir, tstep, s);
        ds              = load(input_file);
        %% differentiate tracks
        ds.up           = {    (ds.xp{2} - ds.xp{1})/(ds.t(2)-ds.t(1))};
        ds.xp           = {1/2*(ds.xp{2} + ds.xp{1})};
        %% add to mean flow correlation
        gpmodel.addVarianceTrainingData(ds.xp{1}, ds.up{1});
        fprintf(' added %d particles in %0.3fs\n', length(ds.xp{1}), toc(t_add));
    end
end

%% fit variance
UiUj_fit      = gpmodel.fitReynoldsStress(lambdaU, 'ApplyBC', true, 'Symmetric', true);
UiUj_fine     = gpmodel.reynoldsStress([1;0;0]*x1fine);

%% create initial guess
fprintf('creating initial guess for covariance model:\n');
fprintf('sigma = %g\n', sigma_rbf);
Rij_grid    = gpmodel.initialiseCovariance(sigma_rbf, 'NoSlip', true,'Solenoidal',true);
r2origin    = gpmodel.r2vec==0;
r3origin    = gpmodel.r3vec==0;

%% save to file
model_file  = sprintf(model_pat, src_dir);
model_dir   = fileparts(model_file);
mkdir(model_dir);
fprintf('saving to %s\n', model_file);
save(model_file, ...
    'src_dir', 'input_pat', ...
    'sample_range', 'tstep_range', ...
    'flow', ...
    'gpmodel', '-v7.3');
fprintf('done\n');

%% plot fit
figure(1);
clf;
% mean flow
layout=tiledlayout(1,2);
nexttile;
plot(x1fine, Ui_fine(2,:)/flow.u_tau, 'r-');
hold on;
plot(gpmodel.x1vec, Ui_fit(:,2)/flow.u_tau, 'ro');

xlim([-1 0]);
xlabel('$y/h$', 'interpreter', 'latex', 'fontsize', 20);
ylabel('$U^+$', 'interpreter', 'latex', 'fontsize', 20);
set(gca,'TickLabelInterpreter','latex', 'fontsize', 20);
pbaspect([4/3 1 1]);

% Reynolds stress
nexttile;
for i = 1 : 3
    for j = i : 3
        legstr=sprintf('$\\langle u_%d u_%d \\rangle$', i, j);
        plot(x1fine, UiUj_fine(:,i,j)/flow.u_tau^2, '.-', 'DisplayName', legstr);
        hold on;
        set(gca,'ColorOrderIndex',get(gca,'ColorOrderIndex')-1);
        Rij = squeeze(Rij_grid(:,i,:,j,r2origin,r3origin));
        plot(gpmodel.x1vec, diag(Rij)/flow.u_tau^2, 'o-', 'HandleVisibility', 'off')
    end
end
set(legend,'location','northeast','interpreter','latex')
xlim([-1 0]);
xlabel('$y/h$', 'interpreter', 'latex', 'fontsize', 20);
ylabel('$\langle u_i u_j \rangle^+$', 'interpreter', 'latex', 'fontsize', 20);
set(gca,'TickLabelInterpreter','latex', 'fontsize', 20);
pbaspect([4/3 1 1]);

%% plot covariance model
figure(2);
clf;

for i = 1 : 3
    for j = i : 3
        nexttile;
        Rij = squeeze(Rij_grid(:,i,:,j,r2origin,r3origin))/flow.u_tau^2;
        imagesc(gpmodel.x1vec, gpmodel.x1vec, Rij);
        titstr=sprintf('$R_{%d%d}$',i,j);
        xlabel('$x/h$','Interpreter','latex');
        ylabel('$x''/h$','Interpreter','latex');
        title(titstr,'Interpreter','latex');
        set(gca,'fontsize',20,'ticklabelinterpreter','latex');
        axis equal tight xy;
        colorbar;
        Ruu_max=floor(max(abs(UiUj_fine(:,i,j))) / flow.u_tau^2)+1;
        caxis([-1 1]*Ruu_max);
        colormap(redblue)
    end
end

%% plot covariance model in x2-x3 plane
figure(3);
clf;
ix1p=8;

for i = 1 : 3
    for j = i : 3
        nexttile;
        Rij = squeeze(Rij_grid(ix1p,i,ix1p,j,:,:))/flow.u_tau^2;
        imagesc(gpmodel.r2vec, gpmodel.r3vec, Rij.');
        titstr=sprintf('$R_{%d%d}$',i,j);
        xlabel('$r_2/h$','Interpreter','latex');
        ylabel('$r_3/h$','Interpreter','latex');
        title(titstr,'Interpreter','latex');
        set(gca,'fontsize',20,'ticklabelinterpreter','latex');
        axis equal tight xy;
        colorbar;
        Ruu_max=floor(max(abs(UiUj_fine(:,i,j))) / flow.u_tau^2)+1;
        caxis([-1 1]*Ruu_max);
        colormap(redblue)
    end
end
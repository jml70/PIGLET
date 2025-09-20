%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
% perform Kriging reconstruction of turbulent channel flow
addpath([pwd '/../shenfun']);
addpath([pwd '/../misc']);
makepath;

%% input parameters
src_dir         = 'L:\shenfun\Re180\';
correl_pat      = '%s/downsample32x/noise1/72mean/epoch0/GPModel.mat';
input_pat       = '%s/downsample32x/t%06d/s%04d-noise1.mat';
subdomain_range = 1 : 72;
tstep           = 50e3;%50000 : 500 : 60000;
u_noise_var     = 1e-4;         % estimated noise variance
sigma_rbf       = [0.05 .2 .1];  % characteristic width of Gaussian blob model

%% start parallel pool
pool            = gcp('nocreate');
if isempty(pool)
    pool        = parpool('Threads');
end

%% domain for two point correlation
input_file      = sprintf(input_pat, src_dir, tstep(1), subdomain_range(1));
fprintf('loading prototype particle cloud from %s\n', input_file);
ds              = load(input_file);
flow            = ds.flow;
simname         = ds.simname;

% define linearly spaced grid for x1 coordinate
resolution_factor=2;
x1vec           = linspace(-1,0,65);
%x1vec           = [-1 ds.x1ref(2:64) 0];
x1vec           = x1vec(1:resolution_factor:end);
x2vec           = ds.x2ref(1:resolution_factor:end);
x3vec           = ds.x3ref(1:resolution_factor:end);
xwall           = -1;

% create two point correlation object
correlation     = GPChannelFlowCorrelation(x1vec, x2vec, x3vec, xwall);
% specify kinematic viscosity
correlation.nu  = flow.nu;
% reset training data
correlation.resetKernelTrainingData(0);
correlation.modelEpoch = 0;
% manually specify noise variance
correlation.addNoiseTrainingData({[0;0;0]}, {[1;1;1]*sqrt(u_noise_var)});
correlation.noiseVariance = u_noise_var;

%% report
fprintf('    simulation domain is %.3f x %.3f x %.3f\n', ds.flow.domain);
fprintf('reconstruction domain is %.3f x %.3f x %.3f\n', ds.domain_lim);
fprintf('correlation domain is %.3f x %.3f x %.3f\n', correlation.domain);
fprintf('                    = %.3f x %.3f x %.3f input domain size\n', ...
    correlation.domain./ds.domain);

if ds.domain(2) < correlation.domain(2)/2 || ds.domain(3) < correlation.domain(3)/2
    warning('domain size is smaller than correlation periodicity. unexpected results may occur');
end

%% add training data for mean flow field
fprintf('------------------------------------------------------------------\n');
fprintf('Training mean flow field:\n');
for it0 = tstep
    %% iterate over subdomains
    for s = subdomain_range
        %% load particle cloud
        t_add   = tic;
        fprintf('loading particle cloud %2d at t=%d ...', s, it0);
        input_file      = sprintf(input_pat, src_dir, it0, s);
        ds              = load(input_file);
        %% differentiate tracks
        ds.up           = {    (ds.xp{2} - ds.xp{1})/(ds.t(2)-ds.t(1))};
        ds.xp           = {1/2*(ds.xp{2} + ds.xp{1})};
        %% add to mean flow correlation
        correlation.addMeanTrainingData(ds.xp, ds.up);
        fprintf(' added %d particles in %0.3fs\n', length(ds.xp{1}), toc(t_add));
    end
end

%% evaluate fit to mean flow
lambdaU     = 1e-14;
Ui_fit      = correlation.fitMeanFlow(lambdaU);
x1fine      = linspace(-1, 0, 1e4);
[~, Ui_fine]= correlation.reynolds([1;0;0]*x1fine, zeros(3,length(x1fine)));

%% add training data for variance
fprintf('------------------------------------------------------------------\n');
fprintf('Training variance:\n');
for it0 = tstep
    %% iterate over subdomains
    for s = subdomain_range
        %% load particle cloud
        t_add   = tic;
        fprintf('loading particle cloud %2d at t=%d ...', s, it0);
        input_file      = sprintf(input_pat, src_dir, it0, s);
        ds              = load(input_file);
        %% differentiate tracks
        ds.up           = {    (ds.xp{2} - ds.xp{1})/(ds.t(2)-ds.t(1))};
        ds.xp           = {1/2*(ds.xp{2} + ds.xp{1})};
        %% add to mean flow correlation
        correlation.addVarianceTrainingData(ds.xp, ds.up);
        fprintf(' added %d particles in %0.3fs\n', length(ds.xp{1}), toc(t_add));
    end
end

%% fit variance
UiUj_fit      = correlation.fitReynoldsStress(lambdaU, 'ApplyBC', true, 'Symmetric', true);
UiUj_fine     = correlation.reynoldsStress([1;0;0]*x1fine);

%% create initial guess
fprintf('creating initial guess for covariance model:\n');
fprintf('sigma = %g\n', sigma_rbf);
Rij_grid    = correlation.initialiseCovariance(sigma_rbf);
r2origin    = correlation.r2vec==0;
r3origin    = correlation.r3vec==0;

%% save to file
correl_file = sprintf(correl_pat, src_dir);
correl_dir  = fileparts(correl_file);
mkdir(correl_dir);
fprintf('saving to %s\n', correl_file);
save(correl_file, ...
    'src_dir', 'simname', 'flow', 'input_pat', ...
    'subdomain_range', 'tstep', ...
    'correlation', '-v7.3');
fprintf('done\n');

%% plot fit
figure(1);
clf;
% mean flow
layout=tiledlayout(1,2);
nexttile;
plot(x1fine, Ui_fine(2,:)/flow.u_tau, 'r-');
hold on;
plot(correlation.x1vec, Ui_fit(:,2)/flow.u_tau, 'ro');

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
        plot(correlation.x1vec, diag(Rij)/flow.u_tau^2, 'o-', 'HandleVisibility', 'off')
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
        imagesc(correlation.x1vec, correlation.x1vec, Rij);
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
        imagesc(correlation.r2vec, correlation.r3vec, Rij.');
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
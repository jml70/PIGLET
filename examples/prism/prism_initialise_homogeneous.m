%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
% initialise HomogeneousGP model from point cloud of position and velocity data

%% input parameters
% Update this with the path to where the imported tracks have been saved
src_dir         = 'L:\ptvdata\PIGLET\prism\DS10\';
% Specify the pattern under which input velocity fields are saved
input_pat       = '%s/s%04d.mat';
% Specify the range of input data
input_range     = 1 : 120;
% Specify the path of the model used to 
model_pat       = '%s/epoch0/HomogeneousGP.mat';
% Specify an initial guess for the noise variance, in mm^2/s^2
u_noise_var     = [50 50 200];
% Specify the characteristic width of Gaussian blob model
sigma_rbf       = 25;   
% Specify the grid resolution for reconstruction
model_resolution= [50 80 20];
% Specify the maximum number of iterations for fminunc
n_max_iter      = 100; 
% Font size for debugging plots
font_size       = 20;

%% model file
model_file      = sprintf(model_pat, src_dir);
model_dir       = fileparts(model_file);
fprintf('model will be saved to %s\n', model_dir);
if exist(model_dir, 'dir') == 0
    mkdir(model_dir);
end

%% create flow object
% this is used to store useful properties for normalisation and plotting
% later. it can be any arbitrary metadata you like
flow            = struct();
flow.U0         = 150; % freestream velocity, mm/s
flow.nu         = 1;   % kinematic viscosity, mm^2/s
flow.H          = 50;  % prism height, mm

%% domain for two point correlation
input_file      = sprintf(input_pat, src_dir, input_range(1));
fprintf('loading prototype particle cloud from %s\n', input_file);
ds              = load(input_file);

% define grid over twice the size of the measurement domain, allowing padding to account for periodicity
domain_lim      = ds.domain_lim;
x1model         = domain_lim(1,1) + (0 : model_resolution(1)-1) / model_resolution(1) * 2*ds.domain(1);
x2model         = domain_lim(1,2) + (0 : model_resolution(2)-1) / model_resolution(2) * 2*ds.domain(2);
x3model         = domain_lim(1,3) + (0 : model_resolution(3)-1) / model_resolution(3) * 2*ds.domain(3);
% reconstruction grid
% specify the reconstruction grid here to match VIC+ grid
x1vec           = ( 0:32:ds.domain_vx(1)) / ds.domain_vx(1) * ds.domain(1) + ds.domain_lim(1,1);
x2vec           = (16:32:ds.domain_vx(2)) / ds.domain_vx(2) * ds.domain(2) + ds.domain_lim(1,2);
x3vec           = ( 0:32:ds.domain_vx(3)) / ds.domain_vx(3) * ds.domain(3) + ds.domain_lim(1,3);
recon_resolution= [length(x1vec) length(x2vec) length(x3vec)];

dx              = [diff(x1model(1:2)) diff(x2model(1:2)) diff(x3model(1:2))];

% create two point correlation object
gpmodel         = HomogeneousGP(x1model, x2model, x3model);
% specify kinematic viscosity
gpmodel.nu      = flow.nu;
% reset training data
% specify nufft tolerance
gpmodel.nufft_tolerance= 1e-7;

%% report 
rho_p           = ds.np / prod(ds.domain);
ell_p           = rho_p^(-1/3);% mean particle spacing, mm
k_cut           = pi / ell_p;
k_max           = pi ./ dx;
dx_cut          = pi/k_cut;

fprintf('measurement domain:\n');
fprintf('   %5d x %5d x %5d voxel\n', ds.domain_vx);
fprintf('   %5.1f x %5.1f x %5.1f mm\n', ds.domain);
fprintf('   dt = %0.2f ms\n', 1e3*ds.dt);
fprintf('particle concentration:\n')
fprintf('   %d particles\n', ds.np);
fprintf('   mean particle spacing   = %0.2f mm\n', ell_p);
fprintf('   cutoff wavenumber k_cut = %0.2f mm^{-1}\n', k_cut);
fprintf('   maximum wavenumber k_max= %0.2f %0.2f %0.2f mm^{-1}\n', k_max);

%% gather training data for mean flow field
fprintf('------------------------------------------------------------------\n');
fprintf('Training mean flow field:\n');
n_samples = length(input_range);
pos = cell(1,n_samples);
vel = cell(1,n_samples);
% iterate over subdomains
for sidx = 1 : n_samples
    %% load particle cloud
    t_add           = tic;
    s               = input_range(sidx);
    fprintf('loading particle cloud %04d ...\n', s);
    input_file      = sprintf(input_pat, src_dir, s);
    ds              = load(input_file);
    
    %% add data to array
    pos{sidx}       = ds.xp{1};
    vel{sidx}       = ds.up{1}; 
end
pos         = cell2mat(pos);
vel         = cell2mat(vel);
n_p_mean    = size(pos,2) / n_samples;

%% evaluate fit to mean flow
gpmodel.fromPointCloud(pos, vel, ...
    'Scale', sigma_rbf, 'noiseVariance', u_noise_var, ...
    'MaxIterations', n_max_iter, 'm', 10, 'pgtol', 1e-6);

% evaluate mean flow on fine grid for plotting
[x1m,x2m,x3m] = ndgrid(gpmodel.x1vec, gpmodel.x2vec, gpmodel.x3vec);
xquery = [x1m(:) x2m(:) x3m(:)]';
U_mean = gpmodel.meanFlow(xquery);
U_mean = reshape(U_mean, [3 gpmodel.n_x]);
U_mean = permute(U_mean, [2 3 4 1]);

%% report
fprintf('------------------------------------------------------------------\n');
fprintf('reconstruction:\n')
fprintf('   domain        %6.1f x %6.1f x %6.1f mm\n', ds.domain);
fprintf('            from %6.1f   %6.1f   %6.1f mm\n', ds.domain_lim(1,:));
fprintf('             to  %6.1f   %6.1f   %6.1f mm\n', ds.domain_lim(2,:));
fprintf('   resolution    %6d x %6d x %6d vectors\n', recon_resolution);
fprintf('   spacing       %6.2f x %6.2f x %6.2f mm\n', dx);
fprintf('   seeding       %0.0f particles on average\n', n_p_mean);
fprintf('model:\n');
fprintf('   domain        %.1f x %.1f x %.1f mm\n', gpmodel.domain);
fprintf('                 %.3f x %.3f x %.3f input domain size\n', ...
    gpmodel.domain./ds.domain);
fprintf('   %3d modes in x1, k2max ell_p = %0.2f\n', gpmodel.n_x(1), max(gpmodel.k1vec) * ell_p);
fprintf('   %3d modes in x2, k2max ell_p = %0.2f\n', gpmodel.n_x(2), max(gpmodel.k2vec) * ell_p);
fprintf('   %3d modes in x3, k3max ell_p = %0.2f\n', gpmodel.n_x(3), max(gpmodel.k3vec) * ell_p);

if ds.domain(2) < gpmodel.domain(2)/2 || ds.domain(3) < gpmodel.domain(3)/2
    warning('domain size is smaller than correlation periodicity. unexpected results may occur');
end

%% save model
fprintf('saving model to %s... ', model_file);
fs          = struct();
fs.gpmodel  = gpmodel;
fs.flow     = flow;
fs.src_dir  = src_dir;
fs.input_pat= input_pat;
fs.src_range= input_range;
% save grid for reconstruction
fs.x1vec    = x1vec;
fs.x2vec    = x2vec;
fs.x3vec    = x3vec;

save(model_file, '-fromstruct', fs);
fprintf('done\n');

%% plot mean flow
figure(1);
clf;
iz = floor(gpmodel.n_x(3)/4);
abs_U = vecnorm(U_mean,2,4);
% mean flow
cmap = colororder;
imagesc(gpmodel.x2vec, gpmodel.x1vec, squeeze(abs_U(:,:,iz)));
hold on;
quiver(x2m(:,:,iz), x1m(:,:,iz), ...
    squeeze(U_mean(:,:,iz,2)), squeeze(U_mean(:,:,iz,1)), 'k');
% edge of measurement domain
plot(ds.domain_lim([1 2 2 1 1],2), ds.domain_lim([1 1 2 2 1],1), 'k-', 'LineWidth', 2);
axis equal tight xy;

xlim(ds.domain_lim(:,2) + [-10 10]');
ylim(ds.domain_lim(:,1) + [-10 10]');
clim([0 flow.U0]);

set(gca,'FontSize',font_size);
xlabel('x (mm)', 'Interpreter', 'latex');
ylabel('y (mm)', 'Interpreter', 'latex');
cb = colorbar;
title(cb,'$U$ [mm/s]','Interpreter', 'latex');
title('Mean Flow Field','Interpreter','latex');


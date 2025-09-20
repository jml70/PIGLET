%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
% train Gaussian process model of turbulent channel flow
% based on previous reconstructions using Gaussian process regression

addpath([pwd '/../shenfun']);
addpath([pwd '/../misc']);
makepath;

%% input parameters

% where to find the training data
src_dir         = 'L:\ptvdata\SquarePrism\';
if isunix
    src_dir     = '/scratch/jml1g18/SquarePrism/';
end
dset            = 'ds10/120robust';
if ~isempty(getenv('DATASET'))
    dset        = getenv('DATASET');
end

% training dataset
input_pat       = '%s/%s/epoch%d/GPModel-t%05d.mat';
input_file_fun  = @(epoch,s) sprintf(input_pat, src_dir, dset, epoch, s);
output_pat      = '%s/%s/epoch%d/GPModel.mat';
output_file_fun = @(epoch) sprintf(output_pat, src_dir, dset, epoch);

% skip the fitting, just do plot
b_just_plot     = false & ispc;

% range of data to process
epoch           = -1;           % index of epoch, or -1 to use latest

% fitting parameters
b_update_mean   = true;     % iteratively update estimate of mean flow?
b_noslip        = false;    % enforce no slip boundary condition?
b_solenoidal    = true;     % enforce mass continuity?
b_symmetry      = false;    % enforce symmetry in spanwise plane?
b_regularise    = false;    % use energy regularisation to keep energy consistent with one point estimator
n_max_iter      = 50;      % number of iterations to enforce positive definite condition (0 to disable)
pgtol           = 1e-8;     % tolerance on objective function gradient
b_save          = true;   % save to file after?
b_isotropic_noise=false;    % use isotropic noise model?

b_rho_square    = false;     % use squared weight term? (this is a bad idea)

% debug plot options
font_size       = 20;
fig_offset      = 100*(1+epoch) + 0;
x1plot          = -50;

%% get cluster options from environment variables
if ~isempty(getenv('EPOCH'))
    epoch       = str2double(getenv('EPOCH'));
end

%% start parallel pool
pool            = gcp('nocreate');
if isempty(pool)
    pool        = parpool('Threads');
end

%% load correlation object from current epoch
if epoch < 0
    fprintf('Searching for latest epoch...\n');
    epoch       = find_last_file(output_file_fun, 0);
    fprintf('latest model found at epoch %d\n', epoch);
end

if ~b_save
    warning('Save disabled. Result will not be saved.');
end

%% find range of input data from previous epoch
correl_old       = output_file_fun(epoch);
fprintf('Loading correlation object from previous epoch\n');
fprintf('   epoch%d: %s\n', epoch, correl_old);
fs              = load(correl_old, 'sample_range');
sample_range    = fs.sample_range;
fprintf('samples within each timstep:\n');
disp(sample_range);

%% check for existence of training data
% load batches of training data
n_samples_expected = length(sample_range);
sample_range_found = [];
s0vec               = [];
for n = 1 : length(sample_range)
    % index of first sample subdomain/timstep
    input_file  = input_file_fun(epoch, sample_range(n));
    if exist(input_file, 'file') ~= 0
        % add training samples to list of samples used
        fs          = load(input_file, 'sample_range');
        s0vec       = [s0vec; fs.sample_range(1)];
        sample_range_found = union(fs.sample_range, sample_range_found);
    end
end
sample_range_found  = sample_range_found(:)';
n_samples_found     = length(sample_range_found);
b_used_for_training = ismember(sample_range_found, sample_range);
n_batches           = length(s0vec);
fprintf('found training data in %d files\n', n_batches);
fprintf('corresponding to %d samples (expected %d)\n', n_samples_found, n_samples_expected);
if n_batches < 1
    error('no training data found');
end
if n_samples_found < n_samples_expected
    error('found fewer training data than expected');
end
if ~isempty(setdiff(sample_range_found(:), sample_range(:)))
    warning('there were the same number of training data, but the samples were different')
end

%% accumulate training data from files
input_file      = input_file_fun(epoch, s0vec(1));
fprintf('loading training data:\n');
fprintf('   %s\n', input_file);
fs              = load(input_file);
correlation     = fs.correlation;
flow            = fs.flow;

for n = 2 : n_batches
    %% load
    input_file      = input_file_fun(epoch, s0vec(n));
    fprintf('   %s\n', input_file);
    fs_new          = load(input_file);
    %% accumulate
    fs.correlation.accumulate(fs_new.correlation);
    fs.sample_range = union(fs.sample_range, fs_new.sample_range);
end

% check
fprintf('Combined model has data from %d samples\n', fs.correlation.n_train_hyper);
if fs.correlation.n_train_hyper ~= n_samples_found
    warning('expected %d samples', n_samples_found);
end

%% report
fprintf('Updated model contains data from:\n');
disp(fs.sample_range);


%% skip
if b_just_plot
    warning('Skipping fitting. Plotting only.');
else
    %% fit two point velocity correlation
    Rij_grid        = correlation.fit('Solenoidal', b_solenoidal, ...
        'NoSlip', b_noslip, ...
        'MaxIter', n_max_iter, ...
        'PGTol', pgtol, ...
        'Regularise', b_regularise, ...
        'RhoSquare', b_rho_square, ...
        'Symmetry', b_symmetry, ...
        'IsotropicNoise', b_isotropic_noise, ...
        'UpdateMean', b_update_mean);
    
    %% save to file
    % create model corresponding to the next epoch
    correl_out      = output_file_fun(fs.correlation.modelEpoch);
    correl_dir      = fileparts(correl_out);
    if exist(correl_dir,'dir') == 0
        mkdir(correl_dir);
    end
    fs.input_pat        = input_pat;
    fs.subdomain_range  = sample_range;
    % training options
    fs.training                 = struct();
    fs.training.n_max_iter      = n_max_iter;
    fs.training.sample_range    = sample_range;
    fs.training.b_used          = b_used_for_training;
    % details of model and its numerical solution
    fs.training.n_max_iter      = n_max_iter;
    fs.training.pgtol           = pgtol;
    fs.training.b_solenoidal    = b_solenoidal;
    fs.training.b_symmetry      = b_symmetry;
    fs.training.b_noslip        = b_noslip;
    fs.training.b_rho_square    = b_rho_square;
    fs.training.b_regularise    = b_regularise;
    fs.training.b_isotropic_noise=b_isotropic_noise;
    fs.training.b_update_mean   = b_update_mean;
    fprintf('saving to %s\n', correl_out);
    if b_save
        save(correl_out, '-struct', 'fs', '-v7.3');
    else
        warning('Save disabled. Result was not saved.');
    end
    fprintf('done\n');
end

%% do not plot figures on cluster
if isunix
    return;
end

%% evaluate mean flow
fprintf('evaluating mean flow...\n');
[x1m,x2m,x3m]   = ndgrid(correlation.x1vec, correlation.x2vec, correlation.x3vec);
[~,Ui_mean]     = correlation.reynolds([x1m(:) x2m(:) x3m(:)].', zeros(3, numel(x1m)));
Ui_mean         = reshape(Ui_mean, [3 size(x1m)]);
Ui_mean         = permute(Ui_mean, [2 3 4 1]);

%% evaluate solution on Cartesian grid
fprintf('evaluating correlation function...\n');
% inverse transform
Rij_grid        = ifft(ifft(correlation.Rij_four,[],5),[],6,'symmetric');
% shift origin to r2vec==0, r3vec==0
Rij_grid        = fftshift(fftshift(Rij_grid,6),5);
% evaluate inner product with spline
B0x1_grid       = correlation.splinebasis(correlation.x1vec, 0); % zeroth derivative (interpolant) at grid points
Rij_grid        = tensorprod(full(B0x1_grid), Rij_grid, 2, 1);% size now n_spline,3,n_spline,3,n_k2,n_k3
Rij_grid        = tensorprod(Rij_grid, full(B0x1_grid), 3, 2);% size now n_spline,3,3,n_k2,n_k3,n_spline
% order as n_spline,n_spline,n_k2,n_k3,3,3
Rij_grid        = permute(Rij_grid, [1 6 4 5 2 3]);

%% get velocity variance
% estimate from single point statistics
uiuj_ref        = correlation.reynoldsStress([1;0;0]*correlation.x1vec);
% estimate from two point statistics
uiuj_mean       = zeros(correlation.n_x(1), 3, 3);
ir2_origin      = knnsearch(correlation.r2vec(:), 0, 'K', 1);
ir3_origin      = knnsearch(correlation.r3vec(:), 0, 'K', 1);

% single point variance from the training data
uiuj_train      = correlation.uiuj_train/correlation.n_train_hyper;

for ix1 = 1 : correlation.n_x(1)
    uiuj_mean(ix1,:,:) = squeeze(Rij_grid(ix1, ix1, ir2_origin, ir3_origin, :, :));
end

%% plot mean flow profile
figure(fig_offset+1);
clf;

for c = 1 : 3
    legstr = sprintf('Epoch %d', epoch);
    Ui_profile = mean(Ui_mean(:,:,:,c), [2 3]);
    plot(correlation.x1vec, Ui_profile, '.-', 'DisplayName', legstr);
    hold on;
    pbaspect([4/3 1 1]);
    xlabel('$x$ [mm]', 'interpreter', 'latex', 'fontsize', font_size);
    ylabel('$U$ [mm/s]', 'interpreter', 'latex', 'fontsize', font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    set(legend,'location','east');
end

%% plot updated mean flow
figure(fig_offset+2);
clf;
c       = 2;
scale   =.07;
ix3     = round(length(correlation.x3vec)/2);
bg      = Ui_mean(:,:,ix3,c);
cbtitle = '$U$ [mm/s]';

% background
h = pcolor(correlation.x2vec, correlation.x1vec, bg);
set(h,'edgecolor', 'none', 'FaceColor', 'interp');
hold on;
% reconstructed vectors
quiversc(x2m(:,:,ix3), x1m(:,:,ix3), Ui_mean(:,:,ix3,2), Ui_mean(:,:,ix3,1), scale, 'k');

axis equal tight xy;
cb=colorbar;
colormap(redblue);
xlim(correlation.x2vec([1 end]));
ylim(correlation.x1vec([1 end]));
%caxis([0 180]);
caxis([-1 1]*flow.U0);
colormap redblue;
title(cb,cbtitle, 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
%colormap(brewermap(64,'PuBu'))

xlabel('$x$ [mm]', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$y$ [mm]', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);



%% plot Reynolds stres
figure(fig_offset+3);
clf;
% normal reynolds stresses
x1vec=correlation.x1vec;
flow=fs.flow;
U0=fs.flow.U0;
noise=correlation.noiseVariance;
plot(x1vec, (noise(1)+uiuj_mean(:,1,1))/U0^2, 'bx-', 'DisplayName', '$vv$');
hold on;
plot(x1vec,  uiuj_ref(:,1,1)/U0^2, 'bo-', 'DisplayName', '1pt-vv')
%plot(x1vec, uiuj_train(:,1,1)/U0^2, 'bs-', 'DisplayName', '1pt-train')


plot(x1vec, (noise(2)+uiuj_mean(:,2,2))/U0^2, 'rx-', 'DisplayName', '$uu$');
plot(x1vec,  uiuj_ref(:,2,2)/U0^2, 'ro-', 'HandleVisibility', 'off')
%plot(x1vec, uiuj_train(:,2,2)/U0^2, 'rs-', 'DisplayName', '1pt-train')

plot(x1vec, (noise(3)+uiuj_mean(:,3,3))/U0^2, 'gx-', 'DisplayName', '$ww$');
plot(x1vec,  uiuj_ref(:,3,3)/U0^2, 'go-', 'HandleVisibility', 'off')
%plot(x1vec, uiuj_train(:,3,3)/U0^2, 'gs-', 'DisplayName', '1pt-train')


% reynolds shear stress
plot(x1vec, uiuj_mean(:,2,1)/U0^2, 'kx-', 'DisplayName', '$uv$');
plot(x1vec,  uiuj_ref(:,2,1)/U0^2, 'ko-', 'HandleVisibility', 'off')

%plot(x1vec, uiuj_mean(:,1,2)/u_tau^2, 'ko-', 'DisplayName', '$vu$');

% spanwise stresses - should be zero
plot(x1vec, uiuj_mean(:,2,3)/U0^2, 'cx-', 'DisplayName', '$uw$');
plot(x1vec, uiuj_mean(:,3,2)/U0^2, 'mx-', 'DisplayName', '$wu$');
ylim([-0.2 0.2]);

pbaspect([4/3 1 1]);
xlabel('$x$ [mm]', 'interpreter', 'latex', 'fontsize', 20);
ylabel('$\langle u_i u_j\rangle / U_0^2$', 'interpreter', 'latex', 'fontsize', 20);
set(gca,'ticklabelinterpreter','latex','fontsize',20);
set(legend,'interpreter','latex','fontsize',20,'location','south','numcolumns',2);
set(gcf,'FileName','RST_profile.fig');

%% plot two point correlation at x2=x3=0
figure(fig_offset+4);
clf;
layout=tiledlayout(2,3,'TileSpacing','compact','Padding','compact');
for i = 1 : 3
    for j = i : 3
        nexttile;
        bg=Rij_grid(:,:,ir2_origin,ir3_origin,i,j) / flow.U0^2;
        %S=pcolor(x1vec, x1vec, bg);
        S=contourf(x1vec, x1vec,bg,11);
        %set(S,'FaceColor','interp','EdgeColor','none')
        axis equal tight xy;
        titstr=sprintf('i=%d,j=%d',i,j);
        title(titstr,'interpreter','latex','fontsize',20);
        cb=colorbar;
        caxis([-1 1]*0.1);
        xlabel('$x_1$','interpreter','latex','fontsize',20);
        ylabel('$x_1''$','interpreter','latex','fontsize',20);
        set(gca,'TickLabelInterpreter','latex','fontsize',20);
    end
end
colormap redblue;
set(gcf,'FileName','Rij_x1x1_plane.fig');

%% plot velocity covariance in wall-parallel plane
figure(fig_offset+5);
clf;
ix1             = knnsearch(x1vec(:), x1plot);
ix1p            = ix1;
i               = 2;
j               = 2;
clevel          = setdiff(-1 : 0.1 : 1, 0)*.1;

Rij             = squeeze(Rij_grid(ix1p, ix1,:,:,i,j));
Rij             = Rij / flow.U0^2;

S = pcolor(correlation.r2vec, correlation.r3vec, Rij');
hold on;
contour(correlation.r2vec, correlation.r3vec, Rij', clevel, 'k', 'linewidth', 1);
set(S,'Edgecolor','none','facecolor','interp');
axis equal tight xy;
colorbar;
caxis(clevel([1 end]))
colormap redblue;
xlabel('$x/h$', 'interpreter', 'latex','fontsize',font_size);
ylabel('$z/h$', 'interpreter', 'latex','fontsize',font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
set(gcf,'FileName','R22_x2x3_plane.fig');

%% plot streamwise wall normal correlation
figure(fig_offset+6);
clf;
Rij         = squeeze(Rij_grid(ix1p,:,:,ir3_origin,i,j)) / flow.U0^2;

S_plot      = pcolor(correlation.r2vec, correlation.x1vec, Rij);
hold on;
[C,h_contour]=contour(correlation.r2vec, correlation.x1vec, Rij, clevel);
[~,h0]      = contour(correlation.r2vec, correlation.x1vec, Rij, [0 0]);

set(h_contour, 'Color', 'k', 'linewidth', 1, 'linestyle', '--')
set(h0,'color', 'k', 'linewidth', 1, 'linestyle', '-')
set(S_plot, 'EdgeColor', 'none', 'FaceColor', 'interp');
hold on;
plot(0, x1vec(ix1p), 'ko', 'MarkerFaceColor', 'k');

axis equal tight xy;
caxis(clevel([1 end]))
colormap redblue;
cb= colorbar;
titstr=sprintf('$R_{%d%d}^+(%.2f,x,y,0)$', i, j, x1vec(ix1p));
title(cb,titstr,'interpreter','latex','fontsize',font_size);
xlabel('$x/h$','interpreter','latex','fontsize',font_size);
ylabel('$y/h$','interpreter','latex','fontsize',font_size);
set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
set(gcf,'FileName','R22_x1x2_plane.fig');


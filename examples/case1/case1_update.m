%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
% train Gaussian process model of turbulent duct flow
% based on previous reconstructions using Gaussian process regression

addpath([pwd '/../../']);
addpath([pwd '/../../../misc']);
makepath;

%% input parameters
if isunix
    src_dir     = '/scratch/jml1g18/DAChallenge/DA_CASE01_12092025/';
else
    src_dir     = 'L:\DAChallenge\DA_CASE01_12092025\';
end
dset            = 'DA_CASE01_TR/DA_CASE01_TR_ppp_0_050/CV10-SP/';

% training dataset
input_pat       = '%s/%s/epoch%d/MirrorGP128-t%05d.mat';
input_file_fun  = @(epoch,s) sprintf(input_pat, src_dir, dset, epoch, s);
output_pat      = '%s/%s/epoch%d/MirrorGP128.mat';
output_file_fun = @(epoch) sprintf(output_pat, src_dir, dset, epoch);

% flag to disable fitting, e.g. to just plot output
b_fit           = true;%false & ispc;
% save result afterwards?
b_save          = true;

% range of data to process
epoch           = -1;           % index of epoch, or -1 to use latest

% fitting parameters
b_update_mean   = false;     % iteratively update estimate of mean flow?
b_isotropic_noise=false;     % use isotropic noise model?
b_symmetry      = false;      % apply symmetry in y and z plane?

% debug plot options
font_size       = 20;
fig_offset      = 100*(1+epoch) + 10*b_fit + 1;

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
model_old       = output_file_fun(epoch);
fprintf('Loading correlation object from previous epoch\n');
fprintf('   epoch%d: %s\n', epoch, model_old);
fs              = load(model_old, 'src_range');
src_range       = 0:6:50;%fs.src_range;
fprintf('samples within each timstep:\n');
disp(src_range);

%% check for existence of training data
% load batches of training data
n_samples_expected  = length(src_range);
src_range_found   = [];
s0vec               = [];
for n = 1 : length(src_range)
    % index of first sample subdomain/timstep
    input_file  = input_file_fun(epoch, src_range(n));
    if exist(input_file, 'file') ~= 0
        % add training samples to list of samples used
        fs          = load(input_file, 'src_range');
        s0vec       = [s0vec; fs.src_range(1)];
        src_range_found = union(fs.src_range, src_range_found);
    end
end
src_range_found     = src_range_found(:)';
n_samples_found     = length(src_range_found);
b_used_for_training = ismember(src_range_found, src_range);
n_batches           = length(s0vec);
fprintf('found training data in %d files\n', n_batches);
fprintf('corresponding to %d samples (expected %d)\n', n_samples_found, n_samples_expected);
if n_batches < 1
    error('no training data found');
end
if n_samples_found < n_samples_expected
    warning('found fewer training data than expected');
end
if ~isempty(setdiff(src_range_found(:), src_range(:)))
    warning('there were the same number of training data, but the samples were different')
end

%% accumulate training data from files
input_file      = input_file_fun(epoch, s0vec(1));
fprintf('loading training data:\n');
fprintf('   %s\n', input_file);
fs              = load(input_file);
gpmodel         = fs.gpmodel;
flow            = fs.flow;

for n = 2 : n_batches
    %% load
    input_file      = input_file_fun(epoch, s0vec(n));
    fprintf('   %s\n', input_file);
    fs_new          = load(input_file);
    %% accumulate
    fs.gpmodel.accumulate(fs_new.correlation);
    fs.src_range = union(fs.src_range, fs_new.src_range);
end

% check
fprintf('Combined model has data from %d process realisations\n', fs.gpmodel.nWeightVarSum);

%% report
fprintf('Updated model contains data from:\n');
disp(fs.src_range);

%% fit new model
if b_fit
    %% fit two point velocity correlation
    % if b_symmetry is true, apply symmetry in y and z planes
    gpmodel.fit('IsotropicNoise', b_isotropic_noise, ...
        'UpdateMean', b_update_mean, ...
        'MirrorSymmetry', [false b_symmetry b_symmetry]);
    
    %% save to file
    % create model corresponding to the next epoch
    model_out      = output_file_fun(fs.gpmodel.modelEpoch);
    model_dir      = fileparts(model_out);
    if exist(model_dir,'dir') == 0
        mkdir(model_dir);
    end
    fs.input_pat                = input_pat;
    fs.src_range              = src_range;
    % training options
    fs.training                 = struct();
    fs.training.src_range       = src_range;
    fs.training.b_used          = b_used_for_training;
    % details of model and its numerical solution
    fs.training.b_isotropic_noise=b_isotropic_noise;
    fs.training.b_update_mean   = b_update_mean;
    fprintf('saving to %s\n', model_out);
    if b_save
        save(model_out, '-fromstruct', fs, '-v7.3');
    else
        warning('Save disabled. Result was not saved.');
    end
    fprintf('done\n');
else
    warning('Skipping fitting. Plotting only.');
end

%% do not plot figures on cluster
if isunix
    return;
end

%% evaluate mean flow
fprintf('evaluating mean flow...\n');
[x1m,x2m,x3m]   = ndgrid(gpmodel.x1vec, gpmodel.x2vec, gpmodel.x3vec);
xgrid           = [x1m(:) x2m(:) x3m(:)]';
n_grid          = size(x1m);
Ui_mean         = gpmodel.meanFlow(xgrid);
Ui_mean         = reshape(Ui_mean, [3 size(x1m)]);
Ui_mean         = permute(Ui_mean, [2 3 4 1]);

%% evaluate solution on Cartesian grid
fprintf('evaluating correlation function...\n');
% define correlation function on zero centered grid
dx              = gpmodel.domainSize ./ gpmodel.n_x;
r1vec           = (-gpmodel.n_x(1)/2 : +gpmodel.n_x(1)/2) * dx(1);
r2vec           = (-gpmodel.n_x(2)/2 : +gpmodel.n_x(2)/2) * dx(2);
r3vec           = (-gpmodel.n_x(3)/2 : +gpmodel.n_x(3)/2) * dx(3);
[r1m,r2m,r3m]   = ndgrid(r1vec, r2vec, r3vec);
n_r             = size(r1m);
rgrid           = [r1m(:) r2m(:) r3m(:)]';
Rij_grid        = gpmodel.covarianceTensor(rgrid, [0;0;0]);% 3 x P x 3 x 1
Rij_grid        = permute(Rij_grid, [2 1 3 4]);% P x 3 x 3 
Rij_grid        = reshape(Rij_grid, [n_r 3 3]);
u_var           = gpmodel.variance([0;0;0]);

%% report
fprintf('std dev: %6.4f %6.4f %6.4f U_bulk\n', sqrt(u_var)/flow.U_bulk);
fprintf('noise:   %6.4f %6.4f %6.4f U_bulk\n', sqrt(gpmodel.noiseVariance) / flow.U_bulk);

%% plot updated mean flow
figure(fig_offset+2);
clf;
c       = 1;
scale   =.02;
ix1     = 1;%round(length(gpmodel.x3vec)/2);
bg      = squeeze(Ui_mean(ix1,:,:,c));
cbtitle = '$U/U_0$';

% background
h = pcolor(gpmodel.x3vec/flow.h, gpmodel.x2vec/flow.h, bg/flow.U_bulk);
set(h,'edgecolor', 'none', 'FaceColor', 'interp');
hold on;
% reconstructed vectors
quiversc(x3m(ix1,:,:)/flow.h, x2m(ix1,:,:)/flow.h, ...
    Ui_mean(ix1,:,:,3), Ui_mean(ix1,:,:,2), scale, 'k');

axis equal tight xy;
cb=colorbar;
colormap(redblue);
xlim(gpmodel.x3vec([1 gpmodel.n_x(3)])/flow.h);
ylim(gpmodel.x2vec([1 gpmodel.n_x(2)])/flow.h);
%caxis([0 180]);
%caxis([0 1]*flow.U_bulk);
colormap parula;
title(cb,cbtitle, 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
%colormap(brewermap(64,'PuBu'))

xlabel('$x/h$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
titstr = sprintf('Mean Flow, epoch %d', epoch);
title(titstr, 'Interpreter', 'latex', 'fontsize',font_size);

%% plot two point correlation in x1-x2 plane
figure(fig_offset+4);
clf;
layout     = tiledlayout(2,3,'TileSpacing','compact','Padding','compact');
ir3_origin = find(r3vec == 0);
for i = 1 : 3
    for j = i : 3
        nexttile;
        bg=Rij_grid(:,:,ir3_origin,i,j) / mean(u_var);
        clevel = -1:.1:1;
        S=contourf(r2vec/flow.h, r1vec/flow.h, bg, clevel);
        %set(S,'FaceColor','interp','EdgeColor','none')
        axis equal tight xy;
        titstr=sprintf('i=%d,j=%d',i,j);
        title(titstr,'interpreter','latex','fontsize',20);
        cb=colorbar;
        caxis([-1 1]);
        xlabel('$r_2/h$','interpreter','latex','fontsize',20);
        ylabel('$r_1/h$','interpreter','latex','fontsize',20);
        set(gca,'TickLabelInterpreter','latex','fontsize',20);

        xlim([-1 1]);
        ylim([-1 1]);
    end
end
colormap redblue;
set(gcf,'FileName','Rij_x1x2_plane.fig');

%% plot two point correlation in x1-x3 plane
figure(fig_offset+5);
clf;
layout     = tiledlayout(2,3,'TileSpacing','compact','Padding','compact');
ir2_origin = find(r2vec == 0);
for i = 1 : 3
    for j = i : 3
        nexttile;
        bg=squeeze(Rij_grid(:,ir2_origin,:,i,j)) / mean(u_var);
        clevel = -1:.1:1;
        S=contourf(r1vec/flow.h, r3vec/flow.h, bg', clevel);
        %set(S,'FaceColor','interp','EdgeColor','none')
        axis equal tight xy;
        titstr=sprintf('i=%d,j=%d',i,j);
        title(titstr,'interpreter','latex','fontsize',20);
        cb=colorbar;
        clim([-1 1]);
        xlabel('$r_1/h$','interpreter','latex','fontsize',20);
        ylabel('$r_3/h$','interpreter','latex','fontsize',20);
        set(gca,'TickLabelInterpreter','latex','fontsize',20);

        xlim([-1 1]);
        ylim([-1 1]);
    end
end
colormap redblue;
set(gcf,'FileName','Rij_x1x3_plane.fig');

%% plot two point correlation in x2-x3 plane
figure(fig_offset+6);
clf;
layout     = tiledlayout(2,3,'TileSpacing','compact','Padding','compact');
ir1_origin = find(r1vec == 0);
for i = 1 : 3
    for j = i : 3
        nexttile;
        bg=squeeze(Rij_grid(ir1_origin,:,:,i,j)) / mean(u_var);
        clevel = -1:.1:1;
        S=contourf(r3vec/flow.h, r2vec/flow.h, bg, clevel);
        %set(S,'FaceColor','interp','EdgeColor','none')
        axis equal tight xy;
        titstr=sprintf('i=%d,j=%d',i,j);
        title(titstr,'interpreter','latex','fontsize',20);
        cb=colorbar;
        caxis([-1 1]);
        xlabel('$r_3/h$','interpreter','latex','fontsize',20);
        ylabel('$r_2/h$','interpreter','latex','fontsize',20);
        set(gca,'TickLabelInterpreter','latex','fontsize',20);

        xlim([-1 1]);
        ylim([-1 1]);
    end
end
colormap redblue;
set(gcf,'FileName','Rij_x2x3_plane.fig');
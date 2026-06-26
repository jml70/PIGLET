%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
% train Gaussian process model of prism wake flow
% based on previous reconstructions using Gaussian process regression

%% input parameters
% Update this with path where training data are saved
src_dir         = 'L:\ptvdata\PIGLET\prism';
% Specify the dataset within root directory to process
dset            = 'DS10/';
% specify the pattern under which partially trained models have been saved
input_pat       = '%s/%s/epoch%d/HomogeneousGP-t%05d.mat';
input_file_fun  = @(epoch,s) sprintf(input_pat, src_dir, dset, epoch, s);
% specify the pattern which the new model will be saved to
output_pat      = '%s/%s/epoch%d/HomogeneousGP.mat';
output_file_fun = @(epoch) sprintf(output_pat, src_dir, dset, epoch);

% flag to disable fitting, e.g. to just plot output
b_fit           = false;%false & ispc;
% save result afterwards?
b_save          = false;

% range of data to process
% index of epoch, or -1 to use latest
epoch           = 0;           

% fitting parameters
b_update_mean   = true;     % iteratively update estimate of mean flow?
b_isotropic_noise=false;    % use isotropic noise model?

% debug plot options
font_size       = 20;
fig_offset      = 100*(1+epoch) + 0;

%% get cluster options from environment variables
if ~isempty(getenv('DATASET'))
    dset        = getenv('DATASET');
end
if ~isempty(getenv('EPOCH'))
    epoch       = str2num(getenv('EPOCH'));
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
src_range       = fs.src_range;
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
src_range_found  = src_range_found(:)';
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
    gpmodel.fit('IsotropicNoise', b_isotropic_noise, ...
        'UpdateMean', b_update_mean);
    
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
fprintf('variance: %6.2f %6.2f %6.2f mm^2/s^2\n', u_var);
fprintf('noise:    %6.2f mm^2/s^2\n', gpmodel.noiseVariance);

%% plot updated mean flow
figure(fig_offset+2);
clf;
c       = 2;
scale   = .0012;
ix3     = round(length(gpmodel.x3vec)/2);
bg      = mean(Ui_mean(:,:,1:15,c),3)/flow.U0;
cbtitle = '$U/U_0$';

% background
h = pcolor(gpmodel.x2vec/flow.H, gpmodel.x1vec/flow.H, bg);
set(h,'edgecolor', 'none', 'FaceColor', 'interp');
hold on;
% reconstructed vectors
quiversc(x2m(:,:,ix3)/flow.H, x1m(:,:,ix3)/flow.H, ...
   Ui_mean(:,:,ix3,2), Ui_mean(:,:,ix3,1), scale, 'k', 'LineWidth', 1.5);
% ystart = x1vec(1:2:end)/flow.H;
% xstart = x2vec(1)/flow.H* ones(size(ystart));
% streamline(x2m(:,:,ix3)/flow.H, x1m(:,:,ix3)/flow.H, ...
%     Ui_mean(:,:,ix3,2), Ui_mean(:,:,ix3,1), ...
%     xstart, ystart, 'Color', 'k', 'LineWidth', 2);

axis equal tight xy;
cb=colorbar;
xlim(gpmodel.x2vec([1 gpmodel.n_x(2)/2])/flow.H);
ylim(gpmodel.x1vec([1 gpmodel.n_x(1)/2])/flow.H);
%caxis([0 180]);
clim([0 1.1]);
%cmap = brewermap(64,'PuBu');
%cmap = flip(multigradient([1 0 0.5; 1 1 1; 0.5 0.25 0]));
cmap=jet;
colormap(cmap);
title(cb,cbtitle, 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size,'LineWidth',1);
%colormap(brewermap(64,'PuBu'))

xlabel('$x_1/H$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$x_2/H$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size,'LineWidth',2);
titstr = sprintf('Mean Flow, Epoch %d', epoch);
title(titstr, 'Interpreter', 'latex', 'fontsize',font_size);

figstr=sprintf('figures/mean_flow_epoch%d.png', epoch);
exportgraphics(gcf,figstr,'ContentType','image')

%% plot two point correlation in x1-x2 plane
figure(fig_offset+4);
clf;
%layout     = tiledlayout(2,3,'TileSpacing','compact','Padding','compact');
ir3_origin = find(r3vec == 0);
for i = 1% : 3
    for j = i% : 3
        nexttile;
        bg=Rij_grid(:,:,ir3_origin,i,j) / sqrt(u_var(i)*u_var(j));
        clevel = setdiff(-1:.1:1,0);%[-1:0.1:-.1, -0.005, 0.002, 0.1:0.1:1];%
        S=contourf(r2vec/flow.H, r1vec/flow.H, bg, clevel,'LineWidth',1);
        %set(S,'FaceColor','interp','EdgeColor','none')
        axis equal tight xy;
        titstr=sprintf('i=%d,j=%d',i,j);
        %title(titstr,'interpreter','latex','fontsize',20);
        cb=colorbar;
        caxis([-1 1]);
        xlabel('$x_1/H$','interpreter','latex','fontsize',20);
        ylabel('$x_2/H$','interpreter','latex','fontsize',20);
        set([cb gca],'TickLabelInterpreter','latex','fontsize',20);
        title(cb, '$R_{22}(\mathbf{x},0)/\langle u_2^2 \rangle$', 'interpreter','latex')
        %xlim([-1 1]*75);
        %ylim([-1 1]*75);
        ylim([-3 3]);
        xlim([-6 6]);
    end
end
titstr=sprintf('Two-Point Velocity Correlation, Epoch %d', epoch);
title(titstr,'Interpreter','latex','fontsize',20);
%cmap=flip(brewermap(64,'RdBu'));
%cmap = flip(multigradient([1 0 0.5; 1 1 1; 0.5 0.25 0]));
cmap=jet;
colormap(cmap);
set(gcf,'FileName','Rij_x1x2_plane.fig');

figstr=sprintf('figures/Rij_x1x2_plane_epoch%d.png', epoch);
exportgraphics(gcf,figstr,'ContentType','image')

%% plot two point correlation in x1-x3 plane
figure(fig_offset+5);
clf;
layout     = tiledlayout(2,3,'TileSpacing','compact','Padding','compact');
ir2_origin = find(r2vec == 0);
for i = 1 : 3
    for j = i : 3
        nexttile;
        bg=squeeze(Rij_grid(:,ir2_origin,:,i,j)) / sqrt(u_var(i)*u_var(j));
        clevel = -1:.1:1;
        S=contourf(r1vec, r3vec, bg', clevel);
        %set(S,'FaceColor','interp','EdgeColor','none')
        axis equal tight xy;
        titstr=sprintf('i=%d,j=%d',i,j);
        title(titstr,'interpreter','latex','fontsize',20);
        cb=colorbar;
        clim([-1 1]);
        xlabel('$r_1$ [mm]','interpreter','latex','fontsize',20);
        ylabel('$r_3$ [mm]','interpreter','latex','fontsize',20);
        set(gca,'TickLabelInterpreter','latex','fontsize',20);

        %xlim([-1 1]*75);
        %ylim([-1 1]*75);
    end
end
%colormap(brewermap(64,'RdBu'))
set(gcf,'FileName','Rij_x1x3_plane.fig');

%% plot two point correlation in x2-x3 plane
figure(fig_offset+6);
clf;
%layout     = tiledlayout(2,3,'TileSpacing','compact','Padding','compact');
ir1_origin = find(r1vec == 0);
for i = 1% : 3
    for j = 1%i : 3
        nexttile;
        bg=squeeze(Rij_grid(ir1_origin,:,:,i,j))' / sqrt(u_var(i)*u_var(j));
        clevel = -1:.1:1;
        S=contourf(r2vec/flow.H, r3vec/flow.H, bg, clevel);
        %set(S,'FaceColor','interp','EdgeColor','none')
        axis equal tight xy;
        titstr=sprintf('i=%d,j=%d',i,j);
        title(titstr,'interpreter','latex','fontsize',20);
        cb=colorbar;
        caxis([-1 1]);
        xlabel('$x/H$','interpreter','latex','fontsize',20);
        ylabel('$z/H$','interpreter','latex','fontsize',20);
        set(gca,'TickLabelInterpreter','latex','fontsize',20);

        %xlim([-1 1]*75);
        %ylim([-1 1]*75);
    end
end
set(gcf,'FileName','Rij_x2x3_plane.fig');
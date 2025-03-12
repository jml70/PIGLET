%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
% perform Kriging reconstruction of Homogeneous isotropic turbulence
addpath([pwd '/../shenfun']);
addpath([pwd '/../misc']);
makepath;

%% input parameters
if isunix
    src_dir     = '/scratch/jml1g18/turtle/p512/';
else
    src_dir     = 'L:\turtle\p512';
end
input_pat       = '%s/downsample%dx/t%06d/s%04d-t0-32.mat';

%correl_pat      = '%s/downsample%dx/TwoPointSingleTimeCorrelation_t008160.mat';
%correl_pat      = '%s/downsample%dx/noise0/TwoPointSingleTimeCorrelationSpectral_t016352_r3.mat';
%correl_pat      = '%s/downsample%dx/../p512_p008128_p008128_eulerian_reference.mat';
correl_pat      = '%s/downsample%dx/../downsample32x/noise0/TwoPointTwoTimeCorrelationSpectral_acc_t008160.mat';
recon_pat       = '%s/downsample%dx/t%06d/noise0/s%04d-t0-32-cokriging-acc.mat';
n_downsample    = 32;       % factor by which to downsample particles

font_size       = 20;

n_p_max         = 1e5;      % maximum number of particles to use in reconstruction
checkoutput     = false;     % check output exists before processing
uncertainty     = false;    % evaluate kriging uncertainty
cokriging       = true;    % enable co-kriging with vorticity transport eqn
trecon          = 8160;    % timesteps to perform reconstructions for
itrecon         = [1];      % sub-steps to perform reconstructions for
subdomain_range = 1:512;
slurm_task_id       = getenv('SLURM_ARRAY_TASK_ID');
if ~isempty(slurm_task_id)
    slurm_task_id   = str2double(slurm_task_id);
    slurm_chunk_size= 1;
    if ~isempty(getenv('SLURM_ARRAY_CHUNK_SIZE'))
        slurm_chunk_size= str2double(getenv('SLURM_ARRAY_CHUNK_SIZE'));
    end
    subdomain_range = reshape(subdomain_range, [], slurm_chunk_size);
    subdomain_range = subdomain_range(slurm_task_id,:);
else
    subdomain_range = subdomain_range(1);
end
if ~isempty(getenv('DOWNSAMPLE'))
    n_downsample = str2double(getenv('DOWNSAMPLE'));
end

%% start parallel pool
pool            = gcp('nocreate');
if isempty(pool)
    pool        = parpool('Threads');
end

%% load correlation from file
correl_file     = sprintf(correl_pat, src_dir, n_downsample);
fprintf('loading twopoint correlation from %s\n', correl_file);
fs              = load(correl_file);
correlation     = fs.correlation;
clear fs;

%% iterate over timestep and subdomain
for tstep = trecon
    %% iterate over subdomains
    for s = subdomain_range(:)'
        %% check output
        recon_file      = sprintf(recon_pat, src_dir, n_downsample, trecon, s);
        if checkoutput && exist(recon_file, 'file') ~= 0
            warning('output %s already exists, skipping', recon_file);
            continue;
        end

        %% load input
        input_file      = sprintf(input_pat, src_dir, n_downsample, tstep, s);
        fprintf('t=%6d, s=%3d\n', tstep, s);
        fprintf('   loading particle cloud: %s\n', input_file);
        ds              = load(input_file);
        n_t             =  length(ds.t);

        %% differentiate trajectory
        %{
        assert(length(ds.xp) == 2);
        n_p0            = size(ds.xp{1}, 2);
        ds.up           = {    (ds.xp{2} - ds.xp{1})/(ds.t(2)-ds.t(1))};
        ds.xp           = {1/2*(ds.xp{2} + ds.xp{1})};
        ds.ap           = {};
        ds.id           = {1:size(ds.xp{1},2)};
        n_t             = 1;
        %}
        %for it=1:n_t
        %    ds.ap{it}   = cross(ds.ap{it}, ds.up{it}, 1);
        %end

        %% define grid for reconstruction
        % use grid defined by reference
        ds.x1vec        = ds.x1ref;
        ds.x2vec        = ds.x2ref;
        ds.x3vec        = ds.x3ref;
        [x1m,x2m,x3m]   = ndgrid(ds.x1vec, ds.x2vec, ds.x3vec);
        n_grid          = size(x1m);
        ximat           = [x1m(:) x2m(:) x3m(:)].';

        %% reconstruct
        fprintf('   kriging reconstruction:\n');
        ds.ui_recon_t   = cell(1,n_t);
        ds.t_recon      = ds.t(itrecon);
        if ~cokriging
            ds.ap={};
        end
        for it0 = itrecon
            t_interp        = tic;
            if uncertainty
                [ui_recon, ui_uncertainty] = correlation.interpolate(ximat, ds.xp, ds.up, ds.ap, 1:n_t, it0);
            else
                ui_recon        = correlation.interpolate(ximat, ds.xp, ds.up, ds.ap, 1:n_t, it0);
                ui_uncertainty  = nan*ui_recon;
            end
            ui_recon        = permute(reshape(ui_recon      , [3 n_grid]), [2 3 4 1]);
            ui_uncertainty  = permute(reshape(ui_uncertainty, [3 n_grid]), [2 3 4 1]);
            fprintf('   reconstruction took %0.1f s\n', toc(t_interp));
            % save in structure
            ds.ui_recon_t{it0}  = ui_recon;
            ds.ui_uncertainty_t{it0} = ui_uncertainty;
        end
        ds.ui_recon         = ui_recon;% ds.ui_recon_t{ds.tstep==tstep};
        ds.ui_uncertainty   = ui_uncertainty;%ds.ui_uncertainty_t{ds.tstep==tstep};
        ds.t_recon          = mean(ds.t);
        ds.correl_file      = correl_file;

        %% save reconstruction to file
        fprintf('   saving reconstruction to %s\n', recon_file);
        recon_dir       = fileparts(recon_file);
        if exist(recon_dir, 'dir') == 0
            mkdir(recon_dir);
        end
        save(recon_file, '-struct', 'ds', '-v7.3');
    end
end

%% 
if isunix
    return;
end

%% check velocity gradient
% reconstruct velocity gradient at particle locations
%{
[up_recon, vgt_recon] = correlation.interpolate(ds.xp, ds.up, ds.xp{1}, 1, 1, n_modes_max);
% reconstruct velocity on nearby locations
dx      = mean(diff(ds.x1vec))*0.1;
x_plus  = [ds.xp{1}-[dx;0;0], ... 
           ds.xp{1}+[dx;0;0], ...
           ds.xp{1}-[0;dx;0], ...
           ds.xp{1}+[0;dx;0], ...
           ds.xp{1}-[0;0;dx], ...
           ds.xp{1}+[0;0;dx]];
up_plus  = correlation.interpolate(ds.xp, ds.up, x_plus, 1, 1, n_modes_max);
up_plus  = reshape(up_plus, [3 n_p 2 3]);
vgt_fd   = (up_plus(:,:,2,:) - up_plus(:,:,1,:))/(2*dx);
vgt_fd   = permute(vgt_fd, [1 4 2 3]);
vgt_error= vgt_recon - vgt_fd;


%%
fprintf('RMS of velocity gradient: %g\n', rms(vgt_recon(:)));
fprintf('RMS of velocity gradient error: %g\n', rms(vgt_error(:)));
%}

%% interpolate reference on reconstruction grid
xp_sel=ds.xp{1};
up_sel=ds.up{1};
x1vec=ds.x1vec;
x2vec=ds.x2vec;
x3vec=ds.x3vec;
[x1m,x2m,x3m]   = ndgrid(x1vec, x2vec, x3vec);
ui_ref = zeros(size(ui_recon));
for c=1:3
    ui_ref(:,:,:,c) = interpn(ds.x1ref, ds.x2ref, ds.x3ref, ds.ui_ref(:,:,:,c), x1m, x2m, x3m, 'spline');
end
ui_error = ui_recon-ui_ref;
ui_error_profile=squeeze(sqrt(var(ui_error,[],[2 3])));
ui_error_rms = sqrt(squeeze(mean(ui_error.^2, [1 2 3])));
fprintf('RMS error: %g %g %g\n', ui_error_rms);

%% display reconstruction in 3D
figure(1);
clf;
scale=0.05;
plot3(xp_sel(1,:), xp_sel(2,:), xp_sel(3,:), 'ko', 'markerfacecolor', 'k', 'markersize', 4);
hold on;
quiver3sc(xp_sel(1,:), xp_sel(2,:), xp_sel(3,:), ...
    up_sel(1,:), up_sel(2,:), up_sel(3,:), scale, 'k-');

c = 1;
h_slice = slicen(x1vec, x2vec, x3vec, ui_recon(:,:,:,c), x1vec([1 end]), x2vec(end), x3vec(end));
set(h_slice, 'EdgeColor', 'k', 'FaceColor', 'interp');

axis equal xy;
xlim(x1vec([1 end]));
ylim(x2vec([1 end]));
zlim(x3vec([1 end]));
view(30,-60);
camup([1 0 0]);
box on;
xlabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$x/h$', 'interpreter', 'latex', 'fontsize', font_size);
zlabel('$z/h$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
cb=colorbar;
caxis([-1 1]*3);
colormap(redblue);
title(cb,'$v/U_b$', 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);

%% display slice in 2D
figure(2);
clf;
c = 2;
ix3=32;%find(x3vec==0);
scale=.05;
bg = ui_error(:,:,ix3,c);

% background
h = pcolor(x2vec, x1vec, bg);
set(h,'edgecolor', 'none', 'FaceColor', 'interp');
hold on;
% reconstructed vectors
rx=1:2:length(x1vec);
ry=1:2:length(x2vec);
quiversc(x2m(rx,ry,ix3), x1m(rx,ry,ix3), ui_recon(rx,ry,ix3,2), ui_recon(rx,ry,ix3,1), scale, 'r-');
% reference vectors
quiversc(x2m(rx,ry,ix3), x1m(rx,ry,ix3), ui_ref(rx,ry,ix3,2), ui_ref(rx,ry,ix3,1), scale, 'k-');
% data points
%plot(xp_sel(2,:), xp_sel(1,:), 'ro', 'markerfacecolor', 'r', 'markersize', 4);
%quiversc(xp_sel(2,:), xp_sel(1,:), up_sel(2,:), up_sel(1,:), scale, 'r');

axis equal tight xy;
cb=colorbar;
colormap(redblue);
caxis([-1 1]*0.2);
xlim(x2vec([1 end]));
ylim(x1vec([1 end]));
title(cb,'$\Delta u/U_b$', 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);

ylabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
xlabel('$x/h$', 'interpreter', 'latex', 'fontsize', font_size);
title('Reconstruction Error', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);

%% plot error profile
figure(3);
clf;
plot(x1vec, ui_error_profile, '-');
set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
xlabel('$y/h$','interpreter','latex','fontsize',font_size);
ylabel('RMS error $\langle\Delta u^2\rangle^{1/2}$','interpreter','latex','fontsize',font_size);
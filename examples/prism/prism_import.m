%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% import tracks from DaVis 

%% input parameters
% Point this to the sample PIGLET square prism dataset 
src_dir         = 'L:\ptvdata\PIGLET\prism\';
% Pattern with which samples are loaded
src_pat         = '%s/s%04d/';
% Pattern with which samples are saved
dst_pat         = '%s/DS10/s%04d.mat';
% Range of samples to process
sample_range    = 1:120;
% Index of timestep to extract
tidx            = 10;
% ENBW cutoff frequency for spline filter
f_cutoff        = 6;
% Fraction of tracks to retain for cross-validation
f_cross         = 0.9;
% Range to clip measurement domain to
new_bounds_vx   = [96.0, 96.0, -352.0; 2016.0, 1296.0, 128.0];
% Rotation and translation to apply to data (after clipping)
rotation        = [0 1 0; 1 0 0; 0 0 1];
translation     = [0; 295; 0];

%% iterate
n_samples       = length(sample_range);
tic;
for sidx = 1 : n_samples
    %% import tracks from davis format
    t_sample    = tic;
    src_path    = sprintf(src_pat, src_dir, sample_range(sidx));
    fprintf('[%4d/%4d] load %s\n', sidx, n_samples, src_path);
    TS          = TrackSet();
    TS.importDavis(src_path);
    fprintf('    found %d tracks\n', TS.nTracks);

    %% clip and rotate
    % scale bound to physical units
    new_bounds      = zeros(2,3);
    new_bounds(:,1) = new_bounds_vx(:,1) * TS.metadata.VoxelScaleX(1) + TS.metadata.VoxelScaleX(2);
    new_bounds(:,2) = new_bounds_vx(:,2) * TS.metadata.VoxelScaleY(1) + TS.metadata.VoxelScaleY(2);
    new_bounds(:,3) = new_bounds_vx(:,3) * TS.metadata.VoxelScaleZ(1) + TS.metadata.VoxelScaleZ(2);
    % apply bounds to particle tracks
    n_before        = TS.nTracks;
    t_clip          = tic;
    TS.clip(new_bounds);
    t_clip          = toc(t_clip);
    n_after         = TS.nTracks;
    n_removed       = n_before - n_after;
    fprintf('    truncated %d out-of-bounds to %d tracks (%0.2fs)\n', n_removed, n_after, t_clip);

    % rotate 
    TS.transform(rotation, translation);

    %% partition into track sets
    rng(1);
    b_cross         = rand(1, n_after) < f_cross;
    [cross,train]   = TS.partition(b_cross);
    n_train         = nnz(~b_cross);
    n_cross         = nnz( b_cross);
    fprintf('    partitioned into %d training and %d cross-validation tracks\n', n_train, n_cross);

    %% differentiate 
    fprintf('    differentiating %d tracks, f_cut = %0.3fHz\n', n_after, f_cutoff);
    rmse_cross      = train.fitSpline(f_cutoff);
    rmse_train      = cross.fitSpline(f_cutoff);
    fprintf('    rms fit error: %0.3f %0.3f %0.3f mm (training)\n', rmse_train);
    fprintf('                   %0.3f %0.3f %0.3f mm (crossvalidation)\n', rmse_cross);

    %% save to file
    ds              = struct();
    % source of data
    ds.src_dir      = src_path;
    ds.f_crossval   = f_cross;
    % domain size
    ds.domain_lim_vx= new_bounds_vx(:, [2 1 3]);
    ds.domain_lim   = TS.bounds;
    ds.domain_vx    = abs(ds.domain_lim_vx(2,:) - ds.domain_lim_vx(1,:));
    ds.domain       = abs(ds.domain_lim(2,:) - ds.domain_lim(1,:));
    % time
    ds.tstep0       = tidx;
    ds.t0           = TS.time(tidx);
    ds.tstep        = tidx;
    ds.t            = TS.time(tidx);
    ds.dt           = min(diff(TS.time));
    % training data set
    ds.xp           = train.position(tidx);
    ds.up           = train.velocity(tidx);
    ds.ap           = train.acceleration(tidx);
    ds.id           = train.id(tidx);
    ds.np           = length(train.id{tidx});
    % cross-validation dataset
    ds.xp_ref       = cross.position(tidx);
    ds.up_ref       = cross.velocity(tidx);
    ds.ap_ref       = cross.acceleration(tidx);
    ds.id_ref       = cross.id(tidx);
    ds.np_ref       = length(cross.id{tidx});

    dst_path        = sprintf(dst_pat, src_dir, sample_range(sidx));
    dst_dir         = fileparts(dst_path);
    if exist(dst_dir, 'dir') == 0
        mkdir(dst_dir);
    end
    fprintf('    saving to %s\n', dst_path);
    save(dst_path, '-fromstruct', ds, '-v7.3');
    fprintf('    took %0.2f s\n', toc(t_sample));

    clear cross train TS
end

%% debug: plot training and cross-validation data
figure(1);
clf;

% training data
quiver3(ds.xp{1}(1,:), ds.xp{1}(2,:), ds.xp{1}(3,:), ...
        ds.up{1}(1,:), ds.up{1}(2,:), ds.up{1}(3,:), 4, 'filled', 'k');
hold on;
plot3(ds.xp{1}(1,:), ds.xp{1}(2,:), ds.xp{1}(3,:), 'ko', 'MarkerFaceColor', 'k');

% cross-validation data
quiver3(ds.xp_ref{1}(1,:), ds.xp_ref{1}(2,:), ds.xp_ref{1}(3,:), ...
    ds.up_ref{1}(1,:), ds.up_ref{1}(2,:), ds.up_ref{1}(3,:), 4, 'filled', 'r');
hold on;
plot3(ds.xp_ref{1}(1,:), ds.xp_ref{1}(2,:), ds.xp_ref{1}(3,:), 'ro', 'MarkerFaceColor', 'r');


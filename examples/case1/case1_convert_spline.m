%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% create MATLAB formatted data files from data provided in data
% assimilation challenge CASE01
addpath([pwd '/../../']);
makepath;

%% input
mean_file   = 'L:\DAChallenge\plotyz_Retau1000.dat.txt';
src_dir     = 'L:\DAChallenge\DA_CASE01_12092025\DA_CASE01_TR\DA_CASE01_TR_ppp_0_200';
src_pat     = '%s/DA_CASE01_TR_ppp_0_200_PartFile_%04d.dat';
dst_pat     = '%s/CV10-SP/s%04d.mat';
delta_t     = 5.916e-3;% time step for two pulse and TR cases
tstep_range = 0 : 49;
h           = 0.100; % duct size, m
font_size   = 20;
f_crossval  = 0.1;  % retain this fraction of the dataset for cross validation
m_to_vx     = 1024 / 0.1; % approximate scale to convert to voxel units

% details of filtering of tracks
min_length  = 4;                    % minimum track length
f_cutoff    = 1/3 * 0.5/delta_t;    % filter at fraction of Nyquist frequency

% define the grid 
% The results need to be prescribed on a Cartesian grid with constant spacing of 1 mm in each direction. The following ranges are requested:
x1vec       = linspace(0, 100e-3, 101);         % X: 101 grid points, from 𝑥=0 to 𝑥=100 mm
x2vec       = linspace(0.1e-3, 99.1e-3, 100);   % Y: 100 grid points, from 𝑦=0.1 to 𝑦=99.1 mm
x3vec       = linspace(0.1e-3, 99.1e-3, 100);   % Z: 100 grid points, from 𝑧=0.1 to 𝑧=99.1 mm
t_axis      = tstep_range * delta_t;

%% load mean velocity field 
fprintf('loading mean velocity from %s\n', mean_file);
[Vmean,flow]    = case1_loadmean(mean_file);
flow.tau_eta    = 1/sqrt(flow.epsilon/flow.nu);% Kolmogorov timescale of bulk
flow.tau_nu     = flow.delta_nu / flow.u_tau;  % viscous timescale

%% load last timestep to get number of tracks
src_file        = sprintf(src_pat, src_dir, tstep_range(end));
fprintf('loading %s ... \n', src_file);
[x_t, id_t]     = case1_readdata(src_file);
n_tracks        = max(id_t);
fprintf('there are %d tracks\n', n_tracks);

%% load data into track objects
n_tstep         = length(tstep_range);
new_track       = struct('id', nan, 't', t_axis, 'pos', nan(3, n_tstep), 'support', false(1, n_tstep), 'n_support', 0);
tracks          = new_track;
tracks(1:n_tracks)=new_track;

for it = 1:n_tstep
    %% load particle positions 
    src_file    = sprintf(src_pat, src_dir, tstep_range(it));
    fprintf('[t=%3d] loading %s ... \n', it, src_file);
    [x_t, id_t] = case1_readdata(src_file);
    
    %% add to existing tracks
    n_part      = length(id_t);
    fprintf('[t=%3d] found %d particles\n', it, n_part);
    for n = 1 : n_part
        tracks(id_t(n)).id          = id_t(n);
        tracks(id_t(n)).pos(:, it)  = x_t(:, n);
        tracks(id_t(n)).support(it) = true;
        tracks(id_t(n)).n_support   = tracks(id_t(n)).n_support + 1;
    end
end

%% remove short tracks
track_length    = [tracks.n_support];
short           = track_length < min_length;
n_short         = nnz(short);
tracks(short) = [];
n_tracks        = length(tracks);
track_length    = [tracks.n_support];
fprintf('deleted %d short tracks (<%d)\n', n_short, min_length);
fprintf('%d tracks remain\n', n_tracks);
assert(~any(isnan([tracks.id])), 'there were missing tracks');

%% report statistics of track length
mean_length     = mean(track_length);
median_length   = median(track_length);
min_length      = min(track_length);
max_length      = max(track_length);
fprintf('track length:\n');
fprintf('   mean  : %.1f\n', mean_length);
fprintf('   median: %d\n', median_length);
fprintf('   min   : %d\n', min_length);
fprintf('   max   : %d\n', max_length);

%% compute the stencil of a typical track
% this is used for estimation of noise 
n_stencil       = floor(median_length/2)*2 + 1;
t_stencil       = (-floor(n_stencil/2):+floor(n_stencil/2)) * delta_t;
Xstencil        = zeros(1,n_stencil);
Vstencil        = zeros(1,n_stencil);
Astencil        = zeros(1,n_stencil);
omega	        = 2*pi*f_cutoff;
lambda	        = 1/omega^6;

for n = 1 : n_stencil
    dirac       = zeros(1,n_stencil);
    dirac(n)    = 1;
    [x_f,v_f,a_f]= sspl(t_stencil, dirac, [0 0], lambda);
    Xstencil(n) = x_f(1);
    Vstencil(n) = v_f(1);
    Astencil(n) = a_f(1);
end

% for comparison, compute 5-point polynomial fit stencil
t_poly          = (-2:2)*delta_t;
[Xpoly,Vpoly,Apoly] = ppstencil(t_poly, 0, 2);

% report 
fprintf('noise power of velocity stencil: %g\n', sum(Vstencil.^2));
fprintf('noise power of 5-point  stencil: %g\n', sum(Vpoly.^2));

%% plot
figure(1);
clf;
layout = tiledlayout(1,3);

% position
nexttile;
plot(t_stencil, Xstencil, 'k.-', 'DisplayName', 'Spline');
hold on;
plot(t_poly, Xpoly, 'ko-', 'DisplayName', 'Polynomial');
pbaspect([4/3 1 1]);
xlabel('$t$','Interpreter','latex');
ylabel('Coefficient','Interpreter','latex');
title('Position Stencil');

% velocity
nexttile;
plot(t_stencil, Vstencil, 'b.-', 'DisplayName', 'Spline');
hold on;
plot(t_poly, Vpoly, 'bo-', 'DisplayName', 'Polynomial');
pbaspect([4/3 1 1]);
xlabel('$t$','Interpreter','latex');
ylabel('Coefficient','Interpreter','latex');
title('Velocity Stencil');
% acceleration
nexttile;
plot(t_stencil, Astencil, 'r.-', 'DisplayName', 'Spline');
hold on;
plot(t_poly, Apoly, 'ro-', 'DisplayName', 'Polynomial');
pbaspect([4/3 1 1]);
title('Acceleration Stencil');
xlabel('$t$','Interpreter','latex');
ylabel('Coefficient','Interpreter','latex');

%% differentiate tracks
fprintf('cutoff frequency:\n');
fprintf('   f_cut           = %0.2f Hz\n', f_cutoff);
fprintf('   f_cut tau_eta   = %0.3f\n', f_cutoff*flow.tau_eta);
fprintf('   f_cut tau+      = %0.3f\n', f_cutoff*flow.tau_nu);
fprintf('differentiating %d trajectories...\n', n_tracks);

filtered        = cell(1, n_tracks);
track_residual  = zeros(3, n_tracks); 
for n = 1 : n_tracks
    filtered{n} = sspl_track(tracks(n), f_cutoff);
    track_residual(:, n) = mean((tracks(n).pos - filtered{n}.pos).^2, 2, 'omitnan');
end
filtered        = cell2mat(filtered);
mean_residual   = sum(track_residual .* track_length, 2) / sum(track_length);
rms_residual    = sqrt(mean_residual);
fprintf('mean-square residual:\n')
fprintf('   %g %g %g m\n', rms_residual);
fprintf('   %g %g %g vx\n', rms_residual*m_to_vx);

%% export 
for it = 1 : n_tstep 
    %% get valid tracks at this timestep
    pos         = cell2mat(arrayfun(@(x) x.pos(:, it), filtered, 'UniformOutput', false));
    vel         = cell2mat(arrayfun(@(x) x.vel(:, it), filtered, 'UniformOutput', false));
    acc         = cell2mat(arrayfun(@(x) x.acc(:, it), filtered, 'UniformOutput', false));
    idx   = [filtered.id];
    ok          = ~any(isnan(pos),1);
    n_ok        = nnz(ok);
    pos         = pos(:, ok);
    vel         = vel(:, ok);
    acc         = acc(:, ok);
    idx         = idx(1, ok);
    fprintf('[t=%3d] found %d tracks\n', it, n_ok);

    %% save a part for cross-validation
    n_crossval  = floor(f_crossval * n_ok);
    fprintf('   %6d tracks retained for cross-validation\n', n_crossval);
    rand(1);
    i_cv        = randperm(n_ok, n_crossval);
    pos_cv      = pos(:, i_cv);
    vel_cv      = vel(:, i_cv);
    acc_cv      = acc(:, i_cv);
    idx_cv      = idx(1, i_cv);
    % exclude cross-validation data from dataset
    idx(:,i_cv) = [];
    pos(:,i_cv) = [];
    vel(:,i_cv) = [];
    acc(:,i_cv) = [];
    n_part      = length(idx);
    fprintf('   %6d tracks retained\n', length(idx));

    %% create MATLAB format data file
    fs          = struct();
    fs.domain   = [h h h];
    fs.domain_lim=[0 0 0; h h h];
    fs.x1vec    = x1vec;
    fs.x2vec    = x2vec;
    fs.x3vec    = x3vec;
    fs.dt       = delta_t;
    fs.flow     = flow;
    % stencil used for differentiation
    fs.Xstencil = Xstencil;
    fs.Vstencil = Vstencil;
    fs.Astencil = Astencil;

    fs.n_downsample=1;
    fs.np       = n_part;
    fs.tstep    = tstep_range;
    fs.tstep0   = tstep_range(it);
    fs.xp       = {pos};
    fs.up       = {vel};
    fs.ap       = {acc};
    fs.id       = {idx};
    fs.xp_ref   = {pos_cv};
    fs.up_ref   = {vel_cv};
    fs.ap_ref   = {acc_cv};
    fs.id_ref   = {idx_cv};
    fs.xoffset  = [0,0,0];

    %% save 
    dst_file    = sprintf(dst_pat, src_dir, tstep_range(it));
    dst_dir     = fileparts(dst_file);
    if exist(dst_dir, 'dir') == 0
        mkdir(dst_dir);
    end
    fprintf('   saving to %s\n', dst_file);
    %save(dst_file, '-struct', 'fs', '-v7.3');
end
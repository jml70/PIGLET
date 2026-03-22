%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% create MATLAB formatted data files from data provided in data
% assimilation challenge CASE01
addpath([pwd '/../../']);
makepath;

%% input
mean_file   = 'L:\DAChallenge\plotyz_Retau1000.dat.txt';
src_dir     = 'L:\DAChallenge\DA_CASE01\DA_CASE01_TR\DA_CASE01_TR_ppp_0_001';
src_pat     = '%s/DA_CASE01_TR_ppp_0_001_PartFile_%04d.dat';
dst_pat     = '%s/CV10-FP/s%04d.mat';
delta_t     = 5.916e-3;% time step for two pulse and TR cases
tstep_range = 0 : 45;%45;% 0:49;
h           = 0.100; % duct size, m
font_size   = 20;
f_crossval  = 0.1;  % retain this fraction of the dataset for cross validation

% details of stencil for velocity and acceleration
n_stencil   = 4;%5;    % number of points in time
it_stencil  = [0 2 3 5];%-2:2; % time steps for stencil
fit_order   = 2;    % order of polynomial fit for stencil differentiation   
t_stencil   = it_stencil * delta_t; % time points for stencil, relative to central point
t0_stencil  = 2.5*delta_t;    % 

% define the grid 
% The results need to be prescribed on a Cartesian grid with constant spacing of 1 mm in each direction. The following ranges are requested:
x1vec       = linspace(0, 100e-3, 101);         % X: 101 grid points, from 𝑥=0 to 𝑥=100 mm
x2vec       = linspace(0.1e-3, 99.1e-3, 100);   % Y: 100 grid points, from 𝑦=0.1 to 𝑦=99.1 mm
x3vec       = linspace(0.1e-3, 99.1e-3, 100);   % Z: 100 grid points, from 𝑧=0.1 to 𝑧=99.1 mm

%% define stencil for differentiation of particle tracks
[Xstencil,Vstencil,Astencil] = ppstencil(t_stencil, t0_stencil, fit_order);

%% load mean velocity field 
fprintf('loading mean velocity from %s\n', mean_file);
[Vmean,flow] = case1_loadmean(mean_file);

% extract stencils, save for later in flow object
flow.Xstencil = Xstencil;
flow.Vstencil = Vstencil;
flow.Astencil = Astencil;

%% load data 
n_tstep     = length(tstep_range);

for it = 1:n_tstep-1
    %% load particle positions 
    % allocate arrays
    x_t         = cell(1,n_stencil);
    id_t        = cell(1,n_stencil);
    for is = 1 : n_stencil
        tstep   = tstep_range(it) + it_stencil(is);
        src_file= sprintf(src_pat, src_dir, tstep);
        fprintf('loading %s ... \n', src_file);
        [x_t{is}, id_t{is}]= case1_readdata(src_file);
    end

    %% find common particle IDs to identify particle tracks
    id          = id_t{1};
    fprintf('   t%04d has %d particles\n', 1, length(id_t{1}));
    for is = 2 : n_stencil
        id      = intersect(id(:), id_t{is}(:));
        fprintf('   t%04d has %d particles\n', is, length(id_t{is}));
    end
    n_tracks    = length(id);
    fprintf('   %6d tracks in common across stencil\n', n_tracks);
    x_tracks    = zeros(n_stencil, 3, n_tracks);
    id_tracks   = zeros(n_stencil, n_tracks);
    for is = 1 : n_stencil
        [~,ib]  = ismember(id, id_t{is}(:)); % index of common IDs at this timestep
        x_tracks(is,:,:) = reshape(x_t{is}(:,ib), [1 3 n_tracks]); % reshape to (1,3,n_tracks)
        id_tracks(is,:)  = reshape(id_t{is}(ib),  [1   n_tracks]);
    end

    %% differentiate tracks using stencil
    pos         = squeeze(pagemtimes(Xstencil, 'none', x_tracks, 'none')); % (3,n_tracks)
    vel         = squeeze(pagemtimes(Vstencil, 'none', x_tracks, 'none')); % (3,n_tracks)
    acc         = squeeze(pagemtimes(Astencil, 'none', x_tracks, 'none')); % (3,n_tracks)
    idx         = id_tracks(1,:); 
    
    %% save a part for cross-validation
    n_crossval  = floor(f_crossval * n_tracks);
    fprintf('   %6d tracks retained for cross-validation\n', n_crossval);
    rand(1);
    i_cv        = randperm(n_tracks, n_crossval);
    pos_cv      = pos(:, i_cv);
    vel_cv      = vel(:, i_cv);
    acc_cv      = acc(:, i_cv);
    idx_cv      = id_tracks(1, i_cv);
    % exclude cross-validation data from dataset
    idx(:,i_cv) = [];
    pos(:,i_cv) = [];
    vel(:,i_cv) = [];
    acc(:,i_cv) = [];
    n_pairs     = length(idx);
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
    fs.np       = n_pairs;
    fs.tstep    = tstep_range(it) + [0 1];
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
    fprintf('saving to %s\n', dst_file);
    save(dst_file, '-struct', 'fs', '-v7.3');
end

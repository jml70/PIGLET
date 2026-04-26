%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% create MATLAB formatted data files from data provided in data
% assimilation challenge CASE01
addpath([pwd '/../../']);
makepath;

%% input
mean_file   = 'L:\DAChallenge\plotyz_Retau1000.dat.txt';
src_dir     = 'L:\DAChallenge\DA_CASE01\DA_CASE01_FP\DA_CASE01_FP_ppp_0_200';
src_pat     = '%s/DA_CASE01_FP_ppp_0_200_PartFile_%04d.dat';
dst_pat     = '%s/CV10-FPTP/s%04d.mat';
delta_t     = 5.916e-3;% time step for two pulse and TR cases
tstep_range = 0;
h           = 0.100; % duct size, m
font_size   = 20;
f_crossval  = 0.1;  % retain this fraction of the dataset for cross validation

% details of stencil for velocity and acceleration
it_stencil4 = [0 2 3 5]; % time steps for 4-point stencil
it_stencil2 =   [2 3];   % time steps for 2-point stencil
t_stencil4  = it_stencil4 * delta_t; % time points for 4-pulse stencil, relative to central point
t_stencil2  = it_stencil2 * delta_t; % time points for 2-pulse stencil, relative to central point
t0_stencil  = mean(t_stencil4);

% define the grid 
% The results need to be prescribed on a Cartesian grid with constant spacing of 1 mm in each direction. The following ranges are requested:
x1vec       = linspace(0, 100e-3, 101);         % X: 101 grid points, from 𝑥=0 to 𝑥=100 mm
x2vec       = linspace(0.1e-3, 99.1e-3, 100);   % Y: 100 grid points, from 𝑦=0.1 to 𝑦=99.1 mm
x3vec       = linspace(0.1e-3, 99.1e-3, 100);   % Z: 100 grid points, from 𝑧=0.1 to 𝑧=99.1 mm

%% define stencil for differentiation of particle tracks
[Xstencil4,Vstencil4,Astencil4] = ppstencil(t_stencil4, t0_stencil, 2);
[Xstencil2,Vstencil2,Astencil2] = ppstencil(t_stencil2, t0_stencil, 1);

%% load mean velocity field 
fprintf('loading mean velocity from %s\n', mean_file);
[Vmean,flow] = case1_loadmean(mean_file);

% extract stencils, save for later in flow object
flow.Xstencil = Xstencil4;
flow.Vstencil = Vstencil4;
flow.Astencil = Astencil4;

%% load data 
n_tstep     = length(tstep_range);

for it = 1
    %% load particle positions 
    % allocate arrays
    x_t         = cell(1,4);
    id_t        = cell(1,4);
    for is = 1 : 4
        tstep   = tstep_range(it) + it_stencil4(is);
        src_file= sprintf(src_pat, src_dir, tstep);
        fprintf('loading %s ... \n', src_file);
        [x_t{is}, id_t{is}]= case1_readdata(src_file);
        fprintf('t%04d has %d particles\n', 1, length(id_t{is}));
    end

    %% find common particle IDs to identify particle tracks
    % two-point tracks
    id2         = intersect(id_t{2}(:), id_t{3}(:));
    n_tracks2   = length(id2);
    fprintf('   %6d tracks in common across 2-point stencil\n', n_tracks2);
    % four-point tracks
    id4         = intersect(id_t{1}(:), id_t{2}(:));
    id4         = intersect(id4, id_t{3}(:));
    id4         = intersect(id4, id_t{4}(:));
    n_tracks4   = length(id4);
    fprintf('   %6d tracks in common across 4-point stencil\n', n_tracks4);

    % compose 2 point tracks
    x_tracks2   = zeros(3, n_tracks2);
    id_tracks2  = zeros(1, n_tracks2);
    for is = 2 : 3
        [~,ib]  = ismember(id4, id_t{is}(:)); % index of common IDs at this timestep
        x_tracks2(:,:,is-1) = x_t{is}(:,ib);
        id_tracks2(1,:)     = reshape(id_t{is}(ib),  [1   n_tracks2]);
    end
    % compose 4 point tracks
    x_tracks4   = zeros(4, 3, n_tracks4);
    id_tracks4  = zeros(4, n_tracks4);
    for is = 1 : 4
        [~,ib]  = ismember(id4, id_t{is}(:)); % index of common IDs at this timestep
        x_tracks4(is,:,:) = reshape(x_t{is}(:,ib), [1 3 n_tracks4]); % reshape to (1,3,n_tracks)
        id_tracks4(is,:)  = reshape(id_t{is}(ib),  [1   n_tracks4]);
    end

    %% differentiate tracks using stencil
    % 4-point stencil
    pos4        = squeeze(pagemtimes(Xstencil4, 'none', x_tracks4, 'none')); % (3,n_tracks)
    vel4        = squeeze(pagemtimes(Vstencil4, 'none', x_tracks4, 'none')); % (3,n_tracks)
    acc4        = squeeze(pagemtimes(Astencil4, 'none', x_tracks4, 'none')); % (3,n_tracks)
    idx4        = id_tracks4(1,:); 
    % 2-point stencil
    pos2        = (x_tracks2(:,:,2) + x_tracks2(:,:,1)) / 2;
    vel2        = (x_tracks2(:,:,2) - x_tracks2(:,:,1)) / diff(t_stencil2);
    acc2        = zeros(size(pos2));
    idx2        = id_tracks2(1,:);

    %% combine 2-point and 4-point tracks into single list
    % where possible, use 4-point tracks
    % where necessary, use 2-point tracks
    use2p       = ~ismember(idx2(:), idx4(:));
    idx         = [idx4, idx2(1,use2p)];
    pos         = [pos4, pos2(:,use2p)];
    vel         = [vel4, vel2(:,use2p)];
    acc         = [acc4, acc2(:,use2p)];
    n_tracks    = length(idx);
    fprintf('   used %d 2-point tracks and %d 4-point tracks\n', nnz(use2p), n_tracks4);
    
    %% save a part for cross-validation
    n_crossval  = floor(f_crossval * n_tracks);
    fprintf('   %6d tracks retained for cross-validation\n', n_crossval);
    rand(1);
    i_cv        = randperm(n_tracks, n_crossval);
    pos_cv      = pos(:, i_cv);
    vel_cv      = vel(:, i_cv);
    acc_cv      = acc(:, i_cv);
    idx_cv      = idx(1, i_cv);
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
    fs.Xstencil = Xstencil4;
    fs.Vstencil = Vstencil4;
    fs.Astencil = Astencil4;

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

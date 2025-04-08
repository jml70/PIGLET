%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% create MATLAB formatted data files from data provided in data
% assimilation challenge CASE01

%% input
src_dir     = 'L:\DAChallenge\DA_CASE01\DA_CASE01_TR\DA_CASE01_TR_ppp_0_010';
src_pat     = '%s/DA_CASE01_TR_ppp_0_010_PartFile_%04d.dat';
dst_pat     = '%s/s%04d-cv50.mat';
delta_t     = 5.916e-3;% time step for two pulse and TR cases
tstep_range = 0:49;
h           = 0.100; % duct size, m
font_size   = 20;
f_crossval  = 0.5;  % retain this fraction of the dataset for cross validation

% define the grid 
% The results need to be prescribed on a Cartesian grid with constant spacing of 1 mm in each direction. The following ranges are requested:
x1vec       = linspace(0, 100e-3, 101);         % X: 101 grid points, from 𝑥=0 to 𝑥=100 mm
x2vec       = linspace(0.1e-3, 99.1e-3, 100);   % Y: 100 grid points, from 𝑦=0.1 to 𝑦=99.1 mm
x3vec       = linspace(0.1e-3, 99.1e-3, 100);   % Z: 100 grid points, from 𝑧=0.1 to 𝑧=99.1 mm

% boundary condition points: these are a set of points at which the
% boundary condition is enforced
n_bc        = 25; 

%% define boundary condition
% along x2=0 and x3=0 we have the no slip boundary condition
x1bc        = linspace(0, h, n_bc);
x2bc        = linspace(0, h, n_bc);
x3bc        = linspace(0, h, n_bc);
% boundary along x2=0
[x1m,x2m,x3m]=ndgrid(x1bc, 0, x3bc);
pos_bc_x2   = [x1m(:) x2m(:) x3m(:)]';
vel_bc_x2   = zeros(size(pos_bc_x2));
% boundary along x3=0
[x1m,x2m,x3m]=ndgrid(x1bc, x2bc, 0);
pos_bc_x3   = [x1m(:) x2m(:) x3m(:)]';
vel_bc_x3   = zeros(size(pos_bc_x3));
% create common set of BC points
pos_bc      = [pos_bc_x2, pos_bc_x3];
vel_bc      = [vel_bc_x2, vel_bc_x3];
% ensure they are unique
[~,ia]      = unique(pos_bc', 'rows');
pos_bc      = pos_bc(:,ia);
vel_bc      = vel_bc(:,ia);
n_bc_pts    = size(pos_bc,2);

%% load data 
n_tstep     = length(tstep_range);

for it = 1 : n_tstep - 1 
    %% load particle positions at time t=0 and t=1
    src_file0   = sprintf(src_pat, src_dir, tstep_range(it  ));
    src_file1   = sprintf(src_pat, src_dir, tstep_range(it+1));
    fprintf('loading %s\n', src_file0);
    [x_t0,id_t0]= case1_readdata(src_file0);
    fprintf('loading %s\n', src_file1);
    [x_t1,id_t1]= case1_readdata(src_file1);
    % intersect IDs
    [idx,iA,iB] = intersect(id_t0(:), id_t1(:));
    n_t0        = length(id_t0);
    n_t1        = length(id_t1);
    n_pairs_tot = length(idx);
    fprintf('   t0 has %d particles\n', length(id_t0));
    fprintf('   t1 has %d particles\n', length(id_t1));
    fprintf('   %6d pairs in common\n', n_pairs_tot);
    
    x_t0        = x_t0(:,iA);
    x_t1        = x_t1(:,iB);
    pos         = 1/2*(x_t0+x_t1);
    vel         = (x_t1-x_t0)/delta_t;
    idx         = idx';

    %% save a part for cross-validation
    n_crossval  = floor(f_crossval * n_pairs_tot);
    fprintf('   %6d pairs retained for cross-validation\n', n_crossval);
    rand(1);
    i_cv        = randperm(n_pairs_tot, n_crossval);
    pos_cv      = pos(:, i_cv);
    vel_cv      = vel(:, i_cv);
    idx_cv      = idx(1, i_cv);
    % exclude cross-validation data from dataset
    idx(:,i_cv) = [];
    pos(:,i_cv) = [];
    vel(:,i_cv) = [];
    n_pairs     = length(idx);
    fprintf('   %6d pairs retained\n', length(idx));

    %% create MATLAB format data file
    fs          = struct();
    fs.domain   = [h h h];
    fs.domain_lim=[0 0 0; h h h];
    fs.x1vec    = x1vec;
    fs.x2vec    = x2vec;
    fs.x3vec    = x3vec;
    fs.dt       = delta_t;
    
    fs.n_downsample=1;
    fs.np       = n_pairs;
    fs.tstep    = tstep_range(it) + [0 1];
    fs.tstep0   = tstep_range(it);
    fs.xp       = {pos};
    fs.up       = {vel};
    fs.x_bc     = pos_bc;% fixed boundary condition points
    fs.u_bc     = vel_bc;% fixed boundary condition velocity
    fs.id       = {[idx, n_pairs_tot+(1:n_bc_pts)]};
    fs.xp_ref   = {pos_cv};
    fs.up_ref   = {vel_cv};
    fs.id_ref   = {idx_cv};
    fs.xoffset  = [0,0,0];

    %% save 
    dst_file    = sprintf(dst_pat, src_dir, tstep_range(it));
    fprintf('saving to %s\n', dst_file);
    save(dst_file, '-struct', 'fs', '-v7.3');
end


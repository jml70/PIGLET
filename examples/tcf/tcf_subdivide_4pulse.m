%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% subdivide tracks from DNS into subdomains for testing of Gaussian process
% reconstruction
%

%% input parameters
src_dir         = 'L:\shenfun\Re180\';
simname         = 'Re180_128_192_192';
prt_pat         = '%s/%s_tracers.h5';
vel_pat         = '%s/%s_U.h5';
recon_pat       = '%s/downsample%dx/noise1/t%06d/s%04d.mat';
% noise variance determined by 
% [Pstencil,Vstencil,Astencil]= ppkernel(t-t0, 0);
% x_noise_std = 0.01/sqrt(sum(Vstencil.^2))
x_noise_std     = 6.7880e-05;
n_downsample    = 32;        % factor by which to downsample particles
font_size       = 20;
subdomain_range = 1 : 72;

delta_tstep     = [-5 -1 1 5];        % 2:1:2 pattern
%delta_tstep     = [-4 -2 2 4];        % 1:2:1 pattern
tstep0          = 60005;           % reference timestep for velocity field
tstep           = tstep0 + delta_tstep;% range of timesteps to build tracks from

%% get simulation information from particle file
sim_file        = sprintf('%s/%s.h5', src_dir, simname);
fprintf('loading simulation from %s\n', sim_file);
info            = shenfun_read_parameters(sim_file);
flow            = info.flow;
% domain size
domain_lim      = flow.domain;
H               = [-1 1]*domain_lim(:,1);
L               = [-1 1]*domain_lim(:,2);
W               = [-1 1]*domain_lim(:,3);
domain          = [H L W];
h               = H/2; % half height
u_tau           = flow.u_tau;
fprintf('simulation domain is %.3f x %.3f x %.3f\n', domain);
dx2             = L/flow.N(2);
dx3             = W/flow.N(3);

%% get range of timesteps to analyse
prt_file        = sprintf(prt_pat, src_dir, simname);
fprintf('loading particle info from %s\n', sim_file);
dt              = double(h5read(prt_file, '/flow/dt'));
tstep_avail     = double(h5read(prt_file, '/t'));
% choose a subset of timesteps
it0             = find(tstep == tstep0);
assert(all(ismember(tstep, tstep_avail)), 'requested timesteps not available in particle data');
t               = dt*tstep;
t0              = dt*tstep0;
fprintf('particle data available at t=%d .. %d\n', tstep_avail([1 end]));
fprintf('tracks will be reconstructed from t=%d .. %d\n', tstep([1 end]));

%% define domain for reconstruction
vel_file        = sprintf(vel_pat, src_dir, simname);
[x1mesh,x2mesh,x3mesh]= shenfun_read_mesh(vel_file);

% truncate domain
L_truncated     = L/6;
W_truncated     = W/12;
domain_correl_lim= [-1 -L_truncated -W_truncated; 0 L_truncated W_truncated];
domain_recon_lim= [-1 0 0; 0 L_truncated W_truncated];
domain_recon    = diff(domain_recon_lim,1,1);
% padding
padx2           = 0;%dx2;
padx3           = 0;%dx3;
domain_recon_pad= domain_recon_lim + [0 -padx2 -padx3; 0 +padx2 +padx3];

% truncate mesh
ii              = 128:-1:64;%xmesh is ordered backwards
x1vec           = x1mesh(ii,1)';
x2vec           = x2mesh(x2mesh<=L_truncated).';
x3vec           = x3mesh(x3mesh<=W_truncated).';
%x2vec           = x2mesh(x2mesh<=L_truncated).';
%x3vec           = x3mesh(x3mesh<=W_truncated).';
n_grid          = [length(x1vec) length(x2vec) length(x3vec)];
fprintf('reconstruction domain is %.3f x %.3f x %.3f\n', domain_recon);
fprintf('                         %d x %d x %d elements\n', n_grid);

% define subset of original domain
x2box           = (0 : round(domain(2)/domain_recon(2))-1)*domain_recon(2);
x3box           = (0 : round(domain(3)/domain_recon(3))-1)*domain_recon(3);
n_offset        = [length(x2box) length(x3box)];
[x1off,x2off,x3off]=ndgrid(0,x2box,x3box);
xoffset         = [x1off(:) x2off(:) x3off(:)].';
n_subdomain     = prod(n_offset);
fprintf('split full domain into %d x %d = %d subdomains\n', n_offset, n_subdomain);

%% make output directory
recon_file      = sprintf(recon_pat, src_dir, n_downsample, tstep0,  0);
recon_dir       = fileparts(recon_file);
if exist(recon_dir, 'dir') == 0
    mkdir(recon_dir);
end
clear recon_file;

 %% load reference velocity field and mesh
fprintf('loading reference velocity at timestep %d\n', tstep0);
vel_file        = sprintf(vel_pat, src_dir, simname);
fprintf('   load %s\n', vel_file);
ui_ref          = shenfun_read_velocity(vel_file, tstep0);
fprintf('done\n');

%% load particle cloud data
n_tstep         = length(tstep);
xp_t_ref        = cell(1, n_tstep);
up_t_ref        = cell(1, n_tstep);
ui_t_ref        = cell(1, n_tstep);
for it = 1 : n_tstep
    %% load particle cloud
    fprintf('loading particle cloud at t=%d ...\n', tstep(it));
    dset_t          = h5info(prt_file, sprintf('/%d/', tstep(it)));
    xp              = h5read(prt_file, sprintf('/%d/x',tstep(it)));
    up              = h5read(prt_file, sprintf('/%d/u',tstep(it))); % fluid velocity
    % concatenate clouds
    xp              = xp(:,:);
    up              = up(:,:);
    % downsample number of particles in domain
    n_particles     = floor(size(xp,2) / n_downsample);
    xp              = xp(:,1:n_particles);
    up              = up(:,1:n_particles);
    % wrap at edges of domain
    %xp(2,:)         = mod(xp(2,:), domain(2));
    %xp(3,:)         = mod(xp(3,:), domain(3));
    % store
    xp_t_ref{it}    = xp;
    up_t_ref{it}    = up;
    fprintf('truncated to %d particles\n', n_particles);
end

%% iterate over subdomains
for s = subdomain_range
    %% select subset of particles to use for reconstruction
    xp_sel  = 1/2*(xp_t_ref{2}+xp_t_ref{3}) - xoffset(:, s);
    xp_sel(2,:)= mod(xp_sel(2,:) + L/2, L) - L/2;
    xp_sel(3,:)= mod(xp_sel(3,:) + W/2, W) - W/2;
    sel     = xp_sel(1,:) >= domain_recon_pad(1,1) ...
            & xp_sel(1,:) <= domain_recon_pad(2,1) ...
            & xp_sel(2,:) >= domain_recon_pad(1,2) ...
            & xp_sel(2,:) <= domain_recon_pad(2,2) ...
            & xp_sel(3,:) >= domain_recon_pad(1,3) ...
            & xp_sel(3,:) <= domain_recon_pad(2,3);
    xp_sel  = xp_sel(:, sel);
    n_sel   = nnz(sel);
    id      = find(sel);
    fprintf('subdomain [%+6.3f,%+6.3f], [%+6.3f,%+6.3f], [%+6.3f,%+6.3f] has %d particles\n', ...
        domain_recon_pad + xoffset(:,s)', n_sel);
    fprintf('ranging   [%+6.3f,%+6.3f], [%+6.3f,%+6.3f], [%+6.3f,%+6.3f]\n', ...
        [min(xp_sel,[],2) max(xp_sel,[],2)]' );

    %% select subset of particle tracks
    xp_ref     = cell(1,n_tstep);
    up_ref     = cell(1,n_tstep);
    for it = 1 : n_tstep
        xp_ref{it} = xp_t_ref{it}(:, sel);
        % wrap at edges of domain
        xp_ref{it}(2,:) = mod(xp_ref{it}(2,:) - xoffset(2,s) + L/2, L) - L/2;
        xp_ref{it}(3,:) = mod(xp_ref{it}(3,:) - xoffset(3,s) + W/2, W) - W/2;
        % store velocities
        up_ref{it} = up_t_ref{it}(:, sel);
    end
    % acceleration approximated as constant over interval t(2) to t(3)
    ap_ref          = (up_ref{3}-up_ref{2})/(t(3)-t(2));
    ap_ref          = repelem({ap_ref}, 1, n_tstep);

    %% add noise
    xp_noisy        = cell2mat(reshape(xp_ref, [1 1 n_tstep]));
    xp_noisy        = permute(xp_noisy, [3 1 2]);
    xp_noisy        = xp_noisy + randn(size(xp_noisy)) * x_noise_std;
    % exclude tracks which enter or leave domain
    out             = any(xp_noisy < domain_recon_pad(1,:) | xp_noisy > domain_recon_pad(2,:), [1 2]);
    id              = id(~out);
    xp_noisy        = xp_noisy(:,:,~out);
    for it = 1 : n_tstep
        xp_ref{it}  = xp_ref{it}(:,~out);
        up_ref{it}  = up_ref{it}(:,~out);
        ap_ref{it}  = ap_ref{it}(:,~out);
    end
    % approximate pos,vel,acc at time t=0 in reference data
    xp_ref_t0       = 1/2*(xp_ref{2}+xp_ref{3});
    up_ref_t0       = 1/2*(up_ref{2}+up_ref{3});
    ap_ref_t0       = 1/2*(ap_ref{2}+ap_ref{3});

    % convert back to cell array for track format
    n_p             = size(xp_noisy,3);
    xp_t            = reshape(mat2cell(permute(xp_noisy, [2 3 1]), 3, n_p, ones(1,n_tstep)), [1 n_tstep]);

    % differentiate track using polynomial interpolation and evaluate at
    % time t=0
    [Xstencil,Ustencil,Astencil]= ppstencil(t-t0, 0);
    ap_t0           = squeeze(pagemtimes(Astencil, xp_noisy));
    up_t0           = squeeze(pagemtimes(Ustencil, xp_noisy));
    xp_t0           = squeeze(pagemtimes(Xstencil, xp_noisy));
    
    fprintf('truncated to %d tracks, rms velocity error %g\n', nnz(~out), rms(up_t0(:)-up_ref_t0(:)));
    disp(corrcoef(ap_t0(:), ap_ref_t0(:)))
    
    %% map to reconstruction domain
    [jj,d2]         = knnsearch(mod(x2mesh(:) - xoffset(2,s), L), x2vec(:), 'K', 1);
    [kk,d3]         = knnsearch(mod(x3mesh(:) - xoffset(3,s), W), x3vec(:), 'K', 1);
    assert(all(abs(d2)<1e-6))
    assert(all(abs(d3)<1e-6))
    ui_recon_ref= ui_ref(ii,jj,kk,:);

    %% save to file
    recon_file  = sprintf(recon_pat, src_dir, n_downsample, tstep0, s);
    fprintf('saving to %s\n', recon_file);
    fs          = struct();
    % dataset
    fs.src_dir  = src_dir;
    fs.simname  = simname;
    fs.n_downsample=n_downsample;
    fs.flow     = flow;
    % grid
    fs.x1ref    = x1vec;
    fs.x2ref    = x2vec;
    fs.x3ref    = x3vec;
    fs.domain   = diff(domain_recon_pad);
    fs.domain_lim= domain_recon_pad;
    % timestep which was reconstructed and offset within domain
    fs.tstep    = tstep;
    fs.tstep0   = tstep0;
    fs.t0       = t0;
    fs.xoffset  = xoffset(:,s);
    % particle velocity data for reconstruction
    fs.t        = t;
    fs.tau      = 0; % time at which track derivatives are evaluated
    fs.dt       = dt;
    fs.xp_t     = xp_t;
    fs.xp       = {xp_t0};
    fs.up       = {up_t0};
    fs.ap       = {ap_t0};
    fs.xp_ref   = xp_ref;
    fs.up_ref   = up_ref;
    fs.ap_ref   = ap_ref;
    fs.id       = id;
    fs.np       = n_p;
    % save stencils
    fs.Xstencil = Xstencil;
    fs.Ustencil = Ustencil;
    fs.Astencil = Astencil;
    % reference velocity field reconstruction
    fs.ui_ref   = ui_recon_ref;
    save(recon_file, '-struct', 'fs');
end

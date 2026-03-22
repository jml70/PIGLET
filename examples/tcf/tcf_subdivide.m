%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% subdivide simulation into subdomains for testing of Kriging
% reconstruction
addpath([pwd '/../shenfun']);
addpath([pwd '/../misc']);
makepath;

%% input parameters
src_dir         = 'L:\shenfun\Re180\';
simname         = 'Re180_128_192_192';
prt_pat         = '%s/%s_tracers.h5';
vel_pat         = '%s/%s_U.h5';
recon_pat       = '%s/downsample%dx/t%06d/s%04d-noise0-pad.mat';
x_noise_std     = 1/sqrt(2)*1e-4;%5e-5;     % uncertainty in particle position
n_downsample    = 32;        % factor by which to downsample particles
font_size       = 20;
subdomain_range = 1 : 72;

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
tstep           = double(h5read(prt_file, '/t'));
% choose a subset of timesteps
tstep           = tstep(1:2:end);%tstep(1:10:end);
t               = dt*tstep;
% time step for particle trajectory
tau             = [-1 1]*dt;
n_tau           = length(tau);
fprintf('particle data available at t=%d .. %d\n', tstep([1 end]));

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
padx2           = dx2;
padx3           = dx3;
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

%% iterate over timesteps
for trecon = tstep.'
    %% make output directory
    recon_file      = sprintf(recon_pat, src_dir, n_downsample, trecon,  0);
    recon_dir       = fileparts(recon_file);
    if exist(recon_dir, 'dir') == 0
        mkdir(recon_dir);
    end
    clear recon_file;

    %% load reference velocity field and mesh
    fprintf('loading reference velocity at timestep %d\n', trecon);
    vel_file        = sprintf(vel_pat, src_dir, simname);
    fprintf('   load %s\n', vel_file);
    ui_ref          = shenfun_read_velocity(vel_file, trecon);
    fprintf('done\n');

    %% load particle cloud
    fprintf('loading particle cloud at t=%d ...\n', trecon);
    dset_t      = h5info(prt_file, sprintf('/%d/', trecon));
    xp          = h5read(prt_file, sprintf('/%d/x',trecon));
    up          = h5read(prt_file, sprintf('/%d/u',trecon)); % fluid velocity
    % concatenate clouds
    xp          = xp(:,:);
    up          = up(:,:);
    % downsample number of particles in domain
    n_particles = floor(size(xp,2) / n_downsample);
    xp          = xp(:,1:n_particles);
    up          = up(:,1:n_particles);
    % wrap at edges of domain
    xp(2,:)     = mod(xp(2,:), domain(2));
    xp(3,:)     = mod(xp(3,:), domain(3));
    fprintf('truncated to %d particles\n', n_particles);

    %% iterate over subdomains
    for s = subdomain_range
        %% select subset of particles to use for reconstruction
        xp_sel  = xp - xoffset(:, s);
        xp_sel(2,:)= mod(xp_sel(2,:) + L/2, L) - L/2;
        xp_sel(3,:)= mod(xp_sel(3,:) + W/2, W) - W/2;
        sel     = xp_sel(1,:) >= domain_recon_pad(1,1) ...
                & xp_sel(1,:) <= domain_recon_pad(2,1) ...
                & xp_sel(2,:) >= domain_recon_pad(1,2) ...
                & xp_sel(2,:) <= domain_recon_pad(2,2) ...
                & xp_sel(3,:) >= domain_recon_pad(1,3) ...
                & xp_sel(3,:) <= domain_recon_pad(2,3);
        xp_sel  = xp_sel(:, sel);
        up_sel  = up(:,sel);
        n_sel   = nnz(sel);
        id      = find(sel);
        fprintf('subdomain [%+6.3f,%+6.3f], [%+6.3f,%+6.3f], [%+6.3f,%+6.3f] has %d particles\n', ...
            domain_recon_pad + xoffset(:,s)', n_sel);
        fprintf('ranging   [%+6.3f,%+6.3f], [%+6.3f,%+6.3f], [%+6.3f,%+6.3f]\n', ...
            [min(xp_sel,[],2) max(xp_sel,[],2)]' );

        %% Taylor series expansion of trajectory
        xp_ref     = cell(1,n_tau);
        up_ref     = cell(1,n_tau);
        for i = 1 : n_tau
            xp_ref{i} = xp_sel + tau(i) * up_sel;
            up_ref{i} = up_sel;% constant velocity
        end

        %% add noise
        xp_noisy        = cell2mat(reshape(xp_ref, [1 1 n_tau]));
        xp_noisy        = permute(xp_noisy, [3 1 2]);
        xp_noisy        = xp_noisy + randn(size(xp_noisy)) * x_noise_std;
        % exclude tracks which enter or leave domain
        out             = any(xp_noisy < domain_recon_pad(1,:) | xp_noisy > domain_recon_pad(2,:), [1 2]);
        id              = id(~out);
        xp_noisy        = xp_noisy(:,:,~out);
        for i = 1 : n_tau
            xp_ref{i}   = xp_ref{i}(:,~out);
            up_ref{i}   = up_ref{i}(:,~out);
        end
        % differentiate track using polynomial interpolation
        [Xstencil,Ustencil,Astencil]= ppstencil(tau);
        up_noisy        = pagemtimes(Ustencil, xp_noisy);
        xp_noisy        = pagemtimes(Xstencil, xp_noisy);
        % convert back to cell array
        n_p             = size(xp_noisy,3);
        xp_t            = reshape(mat2cell(permute(xp_noisy, [2 3 1]), 3, n_p, ones(1,n_tau)), [1 n_tau]);
        up_t            = reshape(mat2cell(permute(up_noisy, [2 3 1]), 3, n_p, ones(1,n_tau)), [1 n_tau]);
        fprintf('truncated to %d tracks, rms velocity error %g\n', nnz(~out), rms(up_t{2}(:)-up_ref{2}(:)));
        
        %% map to reconstruction domain
        [jj,d2]     = knnsearch(mod(x2mesh(:) - xoffset(2,s), L), x2vec(:), 'K', 1);
        [kk,d3]     = knnsearch(mod(x3mesh(:) - xoffset(3,s), W), x3vec(:), 'K', 1);
        assert(all(abs(d2)<1e-6))
        assert(all(abs(d3)<1e-6))
        ui_recon_ref= ui_ref(ii,jj,kk,:);
  
        %% save to file
        recon_file  = sprintf(recon_pat, src_dir, n_downsample, trecon, s);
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
        fs.tstep0   = trecon;
        fs.t0       = dt*trecon;
        fs.xoffset  = xoffset(:,s);
        % particle velocity data for reconstruction
        fs.tstep    = trecon + tau/dt;
        fs.t        = dt*fs.tstep;
        fs.dt       = dt;
        fs.xp       = xp_t;
        fs.up       = up_t;
        fs.xp_ref   = xp_ref;
        fs.up_ref   = up_ref;
        fs.id       = id;
        fs.np       = n_sel;
        % save stencils
        fs.Xstencil = Xstencil;
        fs.Ustencil = Ustencil;
        fs.Astencil = Astencil;
        % reference velocity field reconstruction
        fs.ui_ref   = ui_recon_ref;
        save(recon_file, '-struct', 'fs');
    end
end


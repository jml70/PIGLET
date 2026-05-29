%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% build two point correlation from particle data
addpath([pwd '/../../']);
makepath;

%% input parameters
if isunix
    sim_dir         = '/scratch/jml1g18/turtle/p512_decay/';
else
    sim_dir         = 'L:\turtle\p512_decay';
end
sim_name            = 'p512';
sim_pat             = '%s/%s.h5';
particles_pat       = '%s/%s_particles.h5';
check_pat           = '%s/%s_checkpoint_%d.h5';
recon_pat           = '%s/bigbox%dx/t%06d/s%04d-noise0.mat';

x_noise_std         = 0.5*2.2324e-04;% 3*4.4354e-05, 2.2616e-04;   % uncertainty in particle position
n_downsample        = 32;          % factor by which to downsample particles
n_box_per_side      = 4;            % split domain into equal parts
refinement          = 1;

delta_iter_trk      = [-20 -4 4 20];    % time lag, in number of iterations, for track
delta_iter_fit      = [0];           % time lag, in number of iterations, where polynomial fit is evaluated
polyorder           = 2;                % order of polynomial used for track fitting

iter0               = 16384+32;%9184;            % timestep to begin at
iter1               = 16384+32;            % timestep to stop at
iter0_range         = [iter0:1024:iter1];    % range of timesteps to process
slurm_task_id       = getenv('SLURM_ARRAY_TASK_ID');
if ~isempty(slurm_task_id)
    slurm_task_id   = str2double(slurm_task_id);
    iter0_range     = iter0_range(slurm_task_id);
end
%iter0_range=iter0_range(end);

%% load hdf5 with statistics
sim_file            = sprintf(sim_pat, sim_dir, sim_name);
flow                = turtle_parameters(sim_file);

n_iter	            = flow.iteration;
N		            = flow.N;
dx                  = 2*pi/N;

% timestep
dt                  = flow.parameters.dt;
niter_vel           = double(flow.parameters.niter_out);
niter_part          = double(flow.parameters.niter_part);
% checkpoints
checkpoints_per_file= double(flow.parameters.checkpoints_per_file);

% number of particles
n_particles         = double(flow.parameters.nparticles);
n_particles         = n_particles/n_downsample;

%% define limits for subdomains
box_size            = 2*pi/n_box_per_side; % size of subdomain
n_box               = n_box_per_side^3;
xbox                = (0:n_box_per_side-1)*box_size;
% bottom left corner of subdomain
[x1box,x2box,x3box] = ndgrid(xbox, xbox, xbox);
x0box               = [x1box(:) x2box(:) x3box(:)].';
% shift by half a grid point so that box is centered on grid
x0box               = x0box - dx/2;

%% define coordinate system for two-point correlations
dx                  = 2*pi/N;
kmax                = pi/dx;
x                   = (0:N-1)/N * 2*pi;

% coordinate axis for two-point correlation
r_max               = sqrt(3)*box_size;
rvec                = 0 : dx : r_max;
dk                  = pi/r_max;
xvec                = -r_max : dx : r_max;
n_r                 = length(rvec);
n_x                 = length(xvec);

n_k                 = ceil(r_max/dx);%1 + N/n_box_per_side;
kvec                = (0:n_k-1).'/(n_k-1) * kmax;

%% define timesteps to evaluate correlation functions
n_timestep          = length(iter0_range);
track_length        = length(delta_iter_trk);
fit_length          = length(delta_iter_fit);

%% evaluate correlation functions
for n = 1 : n_timestep
    %% define in/output filenames
    it0             = iter0_range(n);
    iter_trk        = it0 + delta_iter_trk;
    iter_fit        = it0 + delta_iter_fit;
    part_file       = sprintf(particles_pat, sim_dir, sim_name);
    checkpoint0     = sprintf(check_pat, sim_dir, sim_name, floor(it0/(niter_vel*checkpoints_per_file)));

    %% load velocity and pressure field at t0
    fprintf('loading velocity %06d/%s ...\n', it0, checkpoint0);
    ui_full         = turtle_read_checkpoint_velocity_phys(checkpoint0, it0);
    % load pressure
    fprintf('loading pressure %06d/%s ...\n', it0, checkpoint0);
    p_full          = turtle_read_checkpoint_pressure_phys(checkpoint0, it0);

    %% load particle velocity point cloud
    % nearest timestep for Taylor series expansion
    iter_ts0        = round(iter_trk/niter_part)*niter_part;
    %warning('dodgy hack')
    
    % load
    xp_ts0          = cell(1,track_length);
    up_ts0          = cell(1,track_length);
    ap_ts0          = cell(1,track_length);
    for k = 1 : track_length
        fprintf('read particles at t=%d\n', iter_trk(k));
        xp_ts0{k}     = h5read(part_file, sprintf('/tracers0/position/%d', iter_ts0(k)), [1 1], [3 n_particles]);
        up_ts0{k}     = h5read(part_file, sprintf('/tracers0/velocity/%d', iter_ts0(k)), [1 1], [3 n_particles]);
        ap_ts0{k}     = h5read(part_file, sprintf('/tracers0/acceleration/%d', iter_ts0(k)), [1 1], [3 n_particles]);
        xp_ts0{k}     = mod(xp_ts0{k},2*pi);
    end

    %% iterate over subdomains
    tic;
    for s = 1 : n_box
        %% extract subset of particles and velocities
        % select particles which are inside box at iter(1)
        xrel            = mod(xp_ts0{1} - x0box(:,s) + pi, 2*pi) - pi;
        sel             = all(xrel >= 0 & xrel < box_size, 1);

        %% create track using Taylor series expansion
        xp_ref          = cell(1,track_length);
        up_ref          = cell(1,track_length);
        ap_ref          = cell(1,track_length);
        id              = repmat({find(sel)}, [1 track_length]);
        n_sel           = nnz(sel)*ones(1,track_length);
        tau             = (iter_trk - iter_ts0)*dt;
        for k = 1 : track_length
            ap_ref{k}   = ap_ts0{k}(:, sel);% constant acceleration
            up_ref{k}   = up_ts0{k}(:, sel) + tau(k)*ap_ref{k};
            xp_ref{k}   = xp_ts0{k}(:, sel) + tau(k)*up_ts0{k}(:,sel) + 1/2*tau(k)^2*ap_ref{k} - x0box(:,s);
        end

        %% add noise
        rng(1);% make noise repeatable
        xp_noisy        = cell2mat(reshape(xp_ref, [1 1 track_length]));
        xp_noisy        = permute(xp_noisy, [3 1 2]);
        xp_noisy        = xp_noisy + randn(size(xp_noisy)) * x_noise_std;
        % check particles are still in domain
        stillinbox      = all(all(xp_noisy >= 0 & xp_noisy <= box_size, 2), 1);
        xp_noisy        = xp_noisy(:,:,stillinbox);
        n_p             = size(xp_noisy,3);
        % truncate reference data
        xp_ref          = cellfun(@(x)x(:,stillinbox), xp_ref, 'UniformOutput', false);
        up_ref          = cellfun(@(x)x(:,stillinbox), up_ref, 'UniformOutput', false);
        ap_ref          = cellfun(@(x)x(:,stillinbox), ap_ref, 'UniformOutput', false);
        id              = cellfun(@(x)x(:,stillinbox), id    , 'UniformOutput', false);
        
        %% differentiate track using polynomial interpolation
        [Xstencil,Ustencil,Astencil]= ppstencil(delta_iter_trk*dt, delta_iter_fit*dt, polyorder);
        xp              = pagemtimes(Xstencil, xp_noisy);
        up              = pagemtimes(Ustencil, xp_noisy);
        ap              = pagemtimes(Astencil, xp_noisy);
        % convert back to cell array
        xp              = reshape(mat2cell(permute(xp, [2 3 1]), 3, n_p, ones(1,fit_length)), [1 fit_length]);
        up              = reshape(mat2cell(permute(up, [2 3 1]), 3, n_p, ones(1,fit_length)), [1 fit_length]);
        ap              = reshape(mat2cell(permute(ap, [2 3 1]), 3, n_p, ones(1,fit_length)), [1 fit_length]);

        %% map to reconstruction domain
        x1lim           = x0box(1,s) + [0 1]*box_size;
        x2lim           = x0box(2,s) + [0 1]*box_size;
        x3lim           = x0box(3,s) + [0 1]*box_size;
        fprintf('cube %d, [%f,%f], [%f,%f], [%f,%f], %d particles\n', s, x1lim, x2lim, x3lim, n_p);
        ii              = find(x >= x1lim(1) & x <= x1lim(2));
        jj              = find(x >= x2lim(1) & x <= x2lim(2));
        kk              = find(x >= x3lim(1) & x <= x3lim(2));
        x1ref           = x(ii) - x0box(1,s);
        x2ref           = x(jj) - x0box(2,s);
        x3ref           = x(kk) - x0box(3,s);
        ui_ref          = ui_full(ii,jj,kk,:);
        p_ref           = p_full(ii,jj,kk);

        %% check: error in velocity
        u_error         = up{1} - 0.5*(up_ref{2} + up_ref{3});
        a_error         = ap{1} - 0.5*(ap_ref{2} + ap_ref{3});
        SNR_acc         = -10 * log10 ( mean(a_error.^2,'all') / mean(ap{1}.^2, 'all') );
        SNR_vel         = -10 * log10 ( mean(u_error.^2,'all') / mean(up{1}.^2, 'all') );
        fprintf('velocity     mse: %0.3g (should be %0.3g, SNR = %0.2f dB)\n', mean(u_error.^2,'all'), sum(Ustencil.^2)*x_noise_std^2, SNR_vel);
        fprintf('acceleration mse: %0.3g (should be %0.3g, SNR = %0.2f dB)\n', mean(a_error.^2,'all'), sum(Astencil.^2)*x_noise_std^2, SNR_acc);

        %% save to file
        recon_file  = sprintf(recon_pat, sim_dir, n_downsample, it0, s);
        fprintf('saving to %s\n', recon_file);
        fs          = struct();
        % dataset
        fs.src_dir  = sim_dir;
        fs.simname  = sim_name;
        fs.n_downsample=n_downsample;
        fs.flow     = flow;
        % grid
        fs.x1ref    = x1ref(:)';
        fs.x2ref    = x2ref(:)';
        fs.x3ref    = x3ref(:)';
        fs.domain   = [1 1 1]*box_size;
        fs.domain_lim= [0 0 0; 1 1 1]*box_size;% + x0box(:,s)';
        % timestep to be reconstructed and offset within domain
        fs.tstep0   = it0;
        fs.t0       = dt*it0;
        fs.xoffset  = x0box(:,s);
        % noisy trajectory data
        fs.x_noise_std=x_noise_std;
        fs.tracks   = xp_noisy;
        % particle velocity data for reconstruction
        fs.tstep    = iter_fit;
        fs.t        = iter_fit*dt;
        fs.dt       = dt;
        fs.xp       = xp; % position
        fs.up       = up; % velocity
        fs.ap       = ap; % acceleration
        fs.np       = n_sel;
        fs.id       = id; % unique particle identifier
        % reference trajectory data
        fs.tstep_ref= iter_trk;
        fs.t_ref    = iter_trk*dt;
        fs.xp_ref   = xp_ref; % position
        fs.up_ref   = up_ref; % velocity
        fs.ap_ref   = ap_ref; % acceleration
        % stencils
        fs.Xstencil = Xstencil;
        fs.Ustencil = Ustencil;
        fs.Astencil = Astencil;
        % reference velocity field reconstruction
        fs.ui_ref   = ui_ref;
        fs.p_ref    = p_ref;
        % make output directory if necessary
        recon_dir   = fileparts(recon_file);
        if exist(recon_dir, 'dir') == 0
            mkdir(recon_dir);
        end
        % save
        save(recon_file, '-struct', 'fs');
        %warning('not saved')
    end

    %% debug plot
    continue;
    figure(1);
    clf;
    hold on
    for it=1:fit_length
        %plot3(fs.xp{it}(1,:),fs.xp{it}(2,:),fs.xp{it}(3,:),'*'); 
        plot3(fs.xp{it}(1,:),fs.xp{it}(2,:),fs.xp{it}(3,:),'ko','MarkerFaceColor','k','MarkerSize',4); 
    end
    xp_mat = reshape(cell2mat(xp), [3, n_p, fit_length]);
    xp_mat = permute(xp_mat,[1 3 2]);
    for tr=1:n_p
        %plot3(xp_mat(1,:,tr), xp_mat(2,:,tr), xp_mat(3,:,tr), 'ko-');
    end
    set(gca,'ColorOrderIndex',1);
    for it=1:fit_length
        hquiv = quiver3(fs.xp{it}(1,:),fs.xp{it}(2,:),fs.xp{it}(3,:),fs.up{it}(1,:),fs.up{it}(2,:),fs.up{it}(3,:));
        set(hquiv,'linewidth',2);
    end
    axis equal tight
    set(gca,'xtick',[],'ytick',[],'ztick',[]);
    set(gcf,'color','w');
    box on;
    view(3)
    drawnow;
end
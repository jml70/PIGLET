%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% build two-point, two-time correlation 
makepath;

%% input parameters
sim_dir             = 'L:\turtle\p512\';
sim_name            = 'p512';
sim_pat             = '%s/%s.h5';
check_pat           = '%s/%s_checkpoint_%d.h5';
correl_pat          = '%s/%s_u%06d_u%06d.mat';

iter0               = 16352;%16352;     % iteration to begin with
delta_iter          = 0;        % time lag, in number of iterations

font_size           = 24;
b_debug_o2          = true;
b_debug_o3          = false;
b_debug_o4          = false;

%% load hdf5 with statistics
sim_file            = sprintf(sim_pat, sim_dir, sim_name);
info		        = h5info(sim_file);

n_iter	            = double(h5read(sim_file, '/iteration'));
N		            = double(h5read(sim_file, '/parameters/nx'));
vorticity_moments	= h5read(sim_file, '/statistics/moments/vorticity');
velocity_moments	= h5read(sim_file, '/statistics/moments/velocity');
%wslice				= h5read(sim_file, '/statistics/0slices/vorticity/real');
kx                  = h5read(sim_file, '/kspace/kx');
ky                  = h5read(sim_file, '/kspace/ky');
kz                  = h5read(sim_file, '/kspace/kz');
dx                  = 2*pi/N;
kmax                = pi/dx;
x                   = (0:N-1)/N * 2*pi;

% kinematic viscosity
nu                  = h5read(sim_file, '/parameters/nu'); 
% timestep
dt                  = h5read(sim_file, '/parameters/dt');
niter_vel           = double(h5read(sim_file, '/parameters/niter_out'));
niter_stat          = double(h5read(sim_file, '/parameters/niter_stat'));
niter_part          = double(h5read(sim_file, '/parameters/niter_part'));
% checkpoints
checkpoints_per_file= double(h5read(sim_file, '/parameters/checkpoints_per_file'));

% kinetic energy
uu_t                = squeeze(velocity_moments(1:3,3,:));
uuu_t               = squeeze(velocity_moments(1:3,4,:));
uuuu_t              = squeeze(velocity_moments(1:3,5,:));
iter_stat           = (0:niter_stat:n_iter);

%% define timesteps to evaluate correlation functions
iter0_range         = iter0 : 1024 : n_iter - delta_iter;
iter1_range         = iter0_range + delta_iter;
n_correlations      = length(iter0_range);

for n = 1 : n_correlations
    %% load fourier space velocity field at t0
    it0             = iter0_range(n);
    it1             = iter1_range(n);
    fprintf('two-point correlation %06d-%06d:\n',  it0, it1);
    checkpoint0     = sprintf(check_pat, sim_dir, sim_name, floor(it0/(niter_vel*checkpoints_per_file)));
    fprintf('    loading iteration %06d/%s ...\n', it0, checkpoint0);
    u0_four         = turtle_read_checkpoint_velocity_fourier(checkpoint0, it0);

    %% load fourier space velocity field at t1
    checkpoint1     = sprintf(check_pat, sim_dir, sim_name, floor(it1/(niter_vel*checkpoints_per_file)));
    fprintf('    loading iteration %06d/%s ...\n', it1, checkpoint1);
    u1_four         = turtle_read_checkpoint_velocity_fourier(checkpoint1, it1);

    %% evaluate second correlation function in Fourier domain
    fprintf('    evaluating second order correlation...\n');
    uivj_xk             = zeros([N 3 3 3]); % uivj_xk(x, k, i, j)
    for ij = 1 : 9
        %% evaluate second autocorrelation function in Fourier domain
        [i,j]           = ind2sub([3 3], ij);
        uivj_phys       = u0_four(:,:,:,i) .* conj(u1_four(:,:,:,j));
        % inverse transform
        uivj_phys       = ifft(uivj_phys, N, 3) / N^3;
        uivj_phys       = ifft(uivj_phys, N, 2);
        uivj_phys       = ifft(uivj_phys, N, 1, 'symmetric');
        % uiuj'(x,0,0), uiuj'(0,y,0) and uiuj'(0,0,z)
        uivj_xk(:,1,i,j)= uivj_phys(:,1,1);
        uivj_xk(:,2,i,j)= uivj_phys(1,:,1);
        uivj_xk(:,3,i,j)= uivj_phys(1,1,:);
        clear uivj_phys;
    end

    %{
    %% inverse transform to get physical space u(x,y,z,t0) and u(x,y,z,t1)
    fprintf('    evaluating inverse transform...\n');
    u0_phys         = u0_four;
    u1_phys         = u1_four;
    clear u0_four u1_four;
    u0_phys         = ifft(u0_phys, N, 3);
    u0_phys         = ifft(u0_phys, N, 2);
    u0_phys         = ifft(u0_phys, N, 1, 'symmetric');
    u1_phys         = ifft(u1_phys, N, 3);
    u1_phys         = ifft(u1_phys, N, 2);
    u1_phys         = ifft(u1_phys, N, 1, 'symmetric');

    %% evaluate third order velocity correlation
    uiujvk_xl       = zeros([N 3 3 3 3]); % uivjvk_xl(x, l, i, j, k)
    done            = false([3 3 3]);
    fprintf('    evaluating third order correlation...\n');
    for ijk = 1:3^3
        [i,j,k]                 = ind2sub([3 3 3], ijk);
        % avoid repeat computation of symmetric elements
        if done(j,i,k) % (i,j,k) = (j,i,k)
            uiujvk_xl(:,:,i,j,k) = uiujvk_xl(:,:,j,i,k);
        else
            % evaluate second moment in physical space
            uiuj_phys   = u0_phys(:,:,:,i) .* u0_phys(:,:,:,j);
            % evaluate correlation in x,y,z direction
            for dim = 1 : 3
                otherdims               = setdiff(1:3, dim);
                uiuj_kx                 = fft(uiuj_phys, N, dim);
                vk_kx                   = fft(u1_phys(:,:,:,k), N, dim);
                uiujvk_kx               = mean(uiuj_kx .* conj(vk_kx), otherdims) / N;
                uiujvk_xl(:,dim,i,j,k)  = ifft(uiujvk_kx(:), N, 1, 'symmetric');
                clear uiuj_kx vk_kx uiujvk_kx;
            end
            clear uiuj_phys;
        end
        % mark entry as completed
        done(ijk)         = true;
    end

    %% evaluate fourth order velocity correlation    
    fprintf('    evaluating fourth order correlation...\n');
    uiujvkvl_xm     = zeros([N 3 3 3 3 3]); % uiujvkvl_xm(x, m, i, j, k, l)
    done            = false([3 3 3 3]);
    for ijkl = 1 : 3^4
        [i,j,k,l]   = ind2sub([3 3 3], ijkl);
        % avoid repeat computation of symmetric elements
        if done(i,j,l,k)
            uiujvkvl_xm(:,:,i,j,k,l) = uiujvkvl_xm(:,:,i,j,l,k);
        elseif done(j,i,k,l)
            uiujvkvl_xm(:,:,i,j,k,l) = uiujvkvl_xm(:,:,j,i,k,l);
        elseif done(j,i,l,k)
            uiujvkvl_xm(:,:,i,j,k,l) = uiujvkvl_xm(:,:,j,i,l,k);
        else
            % uiujuk'ul'(kx,ky,kz) -> uiujuk'ul'(x,y,z)
            uiuj_phys   = u0_phys(:,:,:,i) .* u0_phys(:,:,:,j);
            vkvl_phys   = u1_phys(:,:,:,i) .* u1_phys(:,:,:,j);
            % evaluate correlation in x,y,z dimension
            for dim = 1 : 3
                otherdims               = setdiff(1:3, dim);
                uiuj_kx                 = fft(uiuj_phys, N, dim);
                vkvl_kx                 = fft(vkvl_phys, N, dim);
                uiuj_vkvl_kx            = mean(uiuj_kx .* conj(vkvl_kx), otherdims) / N;
                uiujvkvl_xm(:,dim,i,j,k,l) = ifft(uiuj_vkvl_kx(:), N, 1, 'symmetric');
                clear uiuj_kx vkvl_kx uiuj_vkvl_kx
            end
            clear uiuj_phys vkvl_phys;
        end
        % mark entry as completed
        done(ijkl) = true;
    end
    %}

    %% save to file
    correl_file = sprintf(correl_pat, sim_dir, sim_name, it0, it1);
    fprintf('saving to %s\n', correl_file);
    save(correl_file, '-regexp', 'uivj.*', 'x', 'N', 'it0', 'it1');
    %continue;

    %% debug: plot autocorrelation
    if b_debug_o2
        i_stat  = find(iter_stat == it0);
        figure(1);
        clf;
        subplot(2,1,1);
        hold on;
        for c = 1 : 3
            plot(x, uivj_xk(:,c,c,c) / uu_t(c,i_stat), '.-');
        end
        xlabel('$x$','Interpreter','latex','fontsize',font_size);
        ylabel('Autocorrelation $R_{ii}(x \mathbf{e}_i)$','Interpreter','latex','fontsize',font_size);
        set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
        xlim([0 2*pi]);
    
        subplot(2,1,2);
        hold on;
        for i = 1 : 3
            for j = setdiff(1:3,i)
                plot(x, uivj_xk(:,i,j,j) / uu_t(j,i_stat), '.-');
            end
        end
        xlabel('$x$','Interpreter','latex','fontsize',font_size);
        ylabel('Autocorrelation $R_{ii}(x \mathbf{e}_j)$','Interpreter','latex','fontsize',font_size);
        set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
        xlim([0 2*pi]);
    end

    %% plot third order correlation
    if b_debug_o3
        figure(2);
        clf;
        for c = 1 : 3
            plot(x, uiujvk_xl(:,c,c,c,c) / uuu_t(c,i_stat), '.-');
            hold on;
        end
        xlabel('$x$','Interpreter','latex','fontsize',font_size);
        ylabel('Third order correlation $R_{ii,i}(x \mathbf{e}_i)$','Interpreter','latex','fontsize',font_size);
        set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
        xlim([0 2*pi]);
    end

    %% plot fourth order correlation
    if b_debug_o4
        figure(3);
        clf;
        hold on;
        for c = 1 : 3
            plot(x, uiujvkvl_xm(:,c,c,c,c,c) / uuuu_t(c,i_stat), '.-');
        end
        xlabel('$x$','Interpreter','latex','fontsize',font_size);
        ylabel('$R_{ii,ii}(x \mathbf{e}_i)$','Interpreter','latex','fontsize',font_size);
        set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
        xlim([0 2*pi]);
   
    end
end

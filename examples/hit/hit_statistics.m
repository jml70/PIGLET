%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
% evaluate statistics of GP reconstruction in homogeneous, isotropic
% turbulence
addpath([pwd '/../../'])
makepath;

%% input parameters
windowfun           = @hann;
% bins for z-score statistics
n_z_bins            = 200;
z_score_max         = 10;

src_dir             = 'L:\turtle\p512_decay\';
simname             = 'p512';
%dset                = 'bigbox32x';
noiselevel          = 'noise1';
recon_pat           = '%s/%s/t%06d/%s/s%04d-exact128.mat';
recon_stat_pat      = '%s/%s/%s/exact128_statistics.mat';
t_range             = 16416;
subdomain_range     = 1:64;

%% statistics 
stat_file       = sprintf(recon_stat_pat, src_dir, dset, noiselevel);
fprintf('statistics will be saved to %s\n', stat_file);

%% load prototype reconstruction
recon_file      = sprintf(recon_pat, src_dir, dset, t_range(1), noiselevel, subdomain_range(1));
fprintf('loading prototype %s\n', recon_file);
ds              = load(recon_file);
% details of reference simulation
flow            = ds.flow;
% grid
x1ref           = ds.x1ref;
x1vec           = ds.x1vec;
x2vec           = ds.x2vec;
x3vec           = ds.x3vec;
domain          = ds.domain;
domain_lim      = ds.domain_lim;
n_grid          = [length(x1vec) length(x2vec) length(x3vec)];
n_ref           = [length(ds.x1ref) length(ds.x2ref) length(ds.x3ref)];
dx1             = mean(diff(x1vec));
dx2             = mean(diff(x2vec));
dx3             = mean(diff(x3vec));
[x1m,x2m,x3m]   = ndgrid(x1vec, x2vec, x3vec);

%% check for existence
n_timestep      = length(t_range);
n_subdomain     = length(subdomain_range);
sample_exists   = false(n_timestep, n_subdomain);
fprintf('Checking for existence of %d files...\n', numel(sample_exists));
ui_ref_mean     = 0*ds.ui_ref;

for it = 1 : n_timestep
    for is = 1 : n_subdomain
        recon_file  = sprintf(recon_pat, src_dir, dset, t_range(it), noiselevel, subdomain_range(is));
        if exist(recon_file, 'file')
            sample_exists(it,is)=true;
        else
            warning('%s does not exist', recon_file);
        end
    end
end
n_samples       = nnz(sample_exists);

%% iterate over timesteps
% initialise memory for statistics
ui_mse_sample   = zeros(n_subdomain, 3);            % mean square error per sample
ui_error_mean   = zeros([n_grid 3]);                % mean error
wi_error_mean   = zeros([n_grid 3]);                % mean vortictity error
vgt_error_mean  = zeros([n_grid 3 3]);              % mean gradient error
ui_uncertainty_mean=zeros([n_grid 3]);              % mean uncertainty
ui_error_ms     = zeros([n_grid 3]);                % mean square error
wi_error_ms     = zeros([n_grid 3]);                % mean square vorticity error
vgt_error_ms    = zeros([n_grid 3 3]);              % mean square gradient error
Ui_recon        = zeros([n_grid(1) 3]);             % mean velocity profile, reconstruction
Ui_ref          = zeros([n_grid(1) 3]);             % mean velocity profile, reference
uiuj_recon      = zeros([n_grid(1),3,3]);           % Reynolds stress, reconstruction
uiuj_ref        = zeros([n_grid(1),3,3]);           % Reynolds stress, reference
uiuj_recon_ref  = zeros([n_grid(1),3,3]);           % covariance between reference and reconstruction
uiuj_error      = zeros([n_grid(1),3,3]);           % error covariance
up_noise_ms     = zeros(3,1);                       % mean square velocity noise on tracers
ap_noise_ms     = zeros(3,1);                       % mean square acceleration noise on tracers
up_error_mean   = zeros(3,1);                       % mean velocity error on tracers
up_error_ms     = zeros(3,1);                       % mean square velocity error on tracers
ap_error_mean   = zeros(3,1);                       % mean acceleration error on tracers
ap_error_ms     = zeros(3,1);                       % mean square acceleration error on tracers
ap_ms           = zeros(3,1);                       % mean square acceleration measurement 
ap_ms_ref       = zeros(3,1);                       % mean square acceleration ground truth
p_ref_ms        = 0;                                % mean square pressure fluctuation of reference
p_recon_ms      = 0;                                % mean square pressure fluctuation of reconstruction
p_error_ms      = 0;                                % mean square pressure error
% vorticity
Wi_recon        = zeros([n_grid(1) 3]);             % mean vorticity profile, reconstruction
Wi_ref          = zeros([n_grid(1) 3]);             % mean vorticity profile, reference
wiwj_recon      = zeros([n_grid(1),3,3]);           % vorticity variance, reconstruction
wiwj_ref        = zeros([n_grid(1),3,3]);           % vorticity variance, reference
wiwj_recon_ref  = zeros([n_grid(1),3,3]);           % covariance between reference and reconstruction
wiwj_error      = zeros([n_grid(1),3,3]);           % vorticity error covariance
% PSD is evaluated along x1 axis, averaged over x2 and x3
PSD_recon       = zeros([n_grid(1),3]);
PSD_ref         = zeros([n_grid(1),3]);
PSD_recon_ref   = zeros([n_grid(1),3]);
PSD_error       = zeros([n_grid(1),3]);
% wavenumber for PSD
k2_PSD          = [0:floor(n_grid(2)/2), floor(-n_grid(2)/2+1):-1] / n_grid(2) * 2*pi/dx2;
k3_PSD          = [0:floor(n_grid(3)/2), floor(-n_grid(3)/2+1):-1] / n_grid(3) * 2*pi/dx3;
k_PSD           = k2_PSD;
% z-score
z_score_edges   = linspace(-1, 1, n_z_bins+1) * z_score_max;
z_score_bins    = 1/2*(z_score_edges(1:end-1) + z_score_edges(2:end));
z_score_hist    = zeros(1, n_z_bins);
z_score_ms      = zeros([n_grid(1) 3]);                % mean z-score variance

% store datasets in array for later
samples         = cell(n_timestep, n_subdomain);
n_p_recon       = zeros(n_timestep, n_subdomain); % number of particles used per reconstruction

for it = 1 : n_timestep
    %% iterate over subdomains
    trecon      = t_range(it);
    for s = subdomain_range
        %% load reconstruction from file
        recon_file  = sprintf(recon_pat, src_dir, dset, trecon, noiselevel, s);
        fprintf('loading %s\n', recon_file);
        if exist(recon_file,'file') == 0
            warning('%s does not exist, skipping', recon_file);
            continue;
        end
        ds          = load(recon_file);
        flow        = ds.flow;
        samples{it,s==subdomain_range} = ds;
        
        % input to reconstruction
        if isempty(ds.ap{1})
            ds.ap{1} = nan(size(ds.up{1}));
        end
        n_p_recon(it,s==subdomain_range) = size(ds.up{1}, 2);
        xp          = ds.xp{1};
        up          = ds.up{1};
        ap          = ds.ap{1};
        up_ref      = (ds.up_ref{2}+ds.up_ref{3})/2;% reference velocity provided only at intermediate timesteps, interpolate
        ap_ref      = (ds.ap_ref{2}+ds.ap_ref{3})/2;
        % output of reconstruction
        up_recon    = ds.up_recon; % velocity sampled on tracers
        ap_recon    = ds.ap_recon; % acceleration sampled on tracers
        ui_recon    = ds.ui_recon;
        ui_ref      = ds.ui_ref;
        p_recon     = ds.p_recon*1e-3;% correct for density  
        if isfield(ds, 'ui_uncertainty')
            ui_uncertainty=ds.ui_uncertainty;
        else
            ui_uncertainty=nan*ui_recon;
        end
        if isfield(ds, 'p_ref')
            p_ref   = ds.p_ref;
        else
            p_ref   = nan(size(ui_recon(:,:,:,1)));
        end
        if any(isnan(ui_uncertainty(:)))
            warning('uncertainty is missing');
        end
        if any(isnan(p_ref(:)))
            warning('pressure reference is missing');
        end
        % pressure is relative to centre
        p_recon = p_recon - p_recon(64,64,64);
        p_ref   = p_ref   - p_ref(64,64,64);

        %% interpolate reconstruction if necessary
        if ~isequal(ds.x1vec,ds.x1ref) || ~isequal(ds.x2vec,ds.x2ref) || ~isequal(ds.x3vec,ds.x3ref)
            warning('interpolating reference');
            ui_ref = zeros(size(ui_recon));
            if strcmpi(flowtype,'tcf')% NaN for extrapolation?
                extrapval=0;
            else
                extrapval=nan;
            end
            for c = 1 : 3
                ui_ref(:,:,:,c)= interpn(ds.x1ref,ds.x2ref,ds.x3ref,ds.ui_ref(:,:,:,c),x1m,x2m,x3m,'spline', extrapval);
            end
        end

        %% evaluate gradient
        vgt_ref         = zeros([n_grid 3 3]);
        vgt_recon       = zeros([n_grid 3 3]);
        for c = 1 : 3
            [vgt_ref(:,:,:,c,2), vgt_ref(:,:,:,c,1), vgt_ref(:,:,:,c,3)]        = gradient(ui_ref(:,:,:,c), x2vec, x1vec, x3vec);
            [vgt_recon(:,:,:,c,2), vgt_recon(:,:,:,c,1), vgt_recon(:,:,:,c,3)]  = gradient(ui_recon(:,:,:,c), x2vec, x1vec, x3vec);
        end
        wi_ref          = cat(4, vgt_ref(:,:,:,3,2)-vgt_ref(:,:,:,2,3), vgt_ref(:,:,:,1,3)-vgt_ref(:,:,:,3,1), vgt_ref(:,:,:,2,1)-vgt_ref(:,:,:,1,2));
        wi_recon        = cat(4, vgt_recon(:,:,:,3,2)-vgt_recon(:,:,:,2,3), vgt_recon(:,:,:,1,3)-vgt_recon(:,:,:,3,1), vgt_recon(:,:,:,2,1)-vgt_recon(:,:,:,1,2));

        %% evaluate error statistics
        % noise in input
        up_noise        = up - up_ref;
        ap_noise        = ap - ap_ref;
        % error in output
        p_error         = p_recon  - p_ref; 
        up_error        = up_recon - up_ref;   % compared to reference
        ap_error        = ap_recon - ap_ref; % compared to reconstruction
        ui_error        = ui_recon - ui_ref;
        wi_error        = wi_recon - wi_ref;
        vgt_error       = vgt_recon - vgt_ref;
        
        % velocity and acceleration sampled on tracers
        up_noise_ms     = up_noise_ms   + sum(up_noise.^2,2);
        ap_noise_ms     = ap_noise_ms   + sum(ap_noise.^2,2);
        up_error_mean   = up_error_mean + sum(up_error,2);
        up_error_ms     = up_error_ms   + sum(up_error.^2,2);
        ap_error_mean   = ap_error_mean + sum(ap_error,2);
        ap_error_ms     = ap_error_ms   + sum(ap_error.^2,2);
        % statistics of pressure and its error
        p_error_ms      = p_error_ms    + p_error.^2 / n_samples;
        p_ref_ms        = p_ref_ms      + p_ref.^2 / n_samples;
        p_recon_ms      = p_recon_ms    + p_recon.^2 / n_samples;
        % statistics of velocity reconstruction error
        vgt_error_mean  = vgt_error_mean+ vgt_error/n_samples;
        ui_error_mean   = ui_error_mean + ui_error/n_samples;
        ui_error_ms     = ui_error_ms   + ui_error.^2/n_samples;
        wi_error_mean   = wi_error_mean + wi_error/n_samples;
        wi_error_ms     = wi_error_ms   + wi_error.^2/n_samples;
        vgt_error_ms    = vgt_error_ms  + vgt_error.^2/n_samples;
        ui_mse_sample(s,:)= shiftdim(mean(ui_error.^2, [1 2 3]), 2);
        ui_uncertainty_mean=ui_uncertainty_mean + ui_uncertainty/n_samples;
        % normalised error score
        z_score         = ui_error ./ sqrt(max(0,ui_uncertainty));
        z_score_counts  = histcounts(z_score, z_score_edges);
        z_score_ms      = z_score_ms   + squeeze(mean(z_score.^2, [2 3])) / n_samples;
        z_score_hist    = z_score_hist + z_score_counts;

        %% mean flow statistics
        Ui_ref          = Ui_ref        + squeeze(mean(ui_ref, [2 3])) / n_samples;
        Ui_recon        = Ui_recon      + squeeze(mean(ui_recon, [2 3])) / n_samples;
        uiuj_ref        = uiuj_ref      + squeeze(mean(ui_ref     .* reshape(ui_ref  ,[n_grid 1 3]), [2 3])) / n_samples;
        uiuj_recon      = uiuj_recon    + squeeze(mean(ui_recon   .* reshape(ui_recon,[n_grid 1 3]), [2 3])) / n_samples;
        uiuj_recon_ref  = uiuj_recon_ref+ squeeze(mean(ui_recon   .* reshape(ui_ref  ,[n_grid 1 3]), [2 3])) / n_samples;
        uiuj_error      = uiuj_error    + squeeze(mean(ui_error   .* reshape(ui_error,[n_grid 1 3]), [2 3])) / n_samples;
        % vorticity
        Wi_ref          = Wi_ref        + squeeze(mean(wi_ref, [2 3])) / n_samples;
        Wi_recon        = Wi_recon      + squeeze(mean(wi_recon, [2 3])) / n_samples;
        wiwj_ref        = wiwj_ref      + squeeze(mean(wi_ref     .* reshape(wi_ref  ,[n_grid 1 3]), [2 3])) / n_samples;
        wiwj_recon      = wiwj_recon    + squeeze(mean(wi_recon   .* reshape(wi_recon,[n_grid 1 3]), [2 3])) / n_samples;
        wiwj_recon_ref  = wiwj_recon_ref+ squeeze(mean(wi_recon   .* reshape(wi_ref  ,[n_grid 1 3]), [2 3])) / n_samples;
        wiwj_error      = wiwj_error    + squeeze(mean(wi_error   .* reshape(wi_error,[n_grid 1 3]), [2 3])) / n_samples;
        % acceleration
        ap_ms           = ap_ms         + sum(ap.^2,2);
        ap_ms_ref       = ap_ms_ref     + sum(ap_ref.^2,2);

        %% power spectral density
        sz              = size(ui_ref);
        window          = windowfun(sz(1));
        uhat_ref        = fft(ui_ref   .* window(:), [], 1);
        uhat_recon      = fft(ui_recon .* window(:), [], 1);
        uhat_error      = uhat_recon - uhat_ref;
        PSD_ref         = PSD_ref       + squeeze(mean(uhat_ref   .* conj(uhat_ref  ),[2 3])) / n_samples;
        PSD_recon       = PSD_recon     + squeeze(mean(uhat_recon .* conj(uhat_recon),[2 3])) / n_samples;
        PSD_recon_ref   = PSD_recon_ref + squeeze(mean(uhat_ref   .* conj(uhat_recon),[2 3])) / n_samples;
        PSD_error       = PSD_error     + squeeze(mean(uhat_error .* conj(uhat_error),[2 3])) / n_samples;
    end
end

%% finish off averaging
% sample array
samples        = samples(sample_exists);
n_p_recon      = n_p_recon(sample_exists);

% number density of particles in reconstruction
rho_p_recon     = n_p_recon / prod(domain);
rho_p_mean      = mean(rho_p_recon);
n_p_mean        = mean(n_p_recon);

%
Ui_ref0         = Ui_ref;
Ui_recon0       = Ui_recon;

profile_operator= @(f) squeeze(mean(f(:,2:end-1,2:end-1,:), [2 3]));

% noise in input
up_noise_ms     = up_noise_ms   / sum(n_p_recon);
ap_noise_ms     = ap_noise_ms   / sum(n_p_recon);
% error in particle velocity and acceleration
up_error_mean   = up_error_mean / sum(n_p_recon);
up_error_ms     = up_error_ms   / sum(n_p_recon);
ap_error_mean   = ap_error_mean / sum(n_p_recon);
ap_error_ms     = ap_error_ms   / sum(n_p_recon);
ap_ms_ref       = ap_ms_ref     / sum(n_p_recon);
ap_ms           = ap_ms         / sum(n_p_recon);
% PDF of z-score
z_score_pdf     = z_score_hist / midpoint(z_score_edges, z_score_hist, 2);
% Reynolds stress
uiuj_ref        = uiuj_ref      - Ui_ref   .* reshape(Ui_ref  , [n_grid(1) 1 3]);
uiuj_recon      = uiuj_recon    - Ui_recon .* reshape(Ui_recon, [n_grid(1) 1 3]);
% vorticity variance
wiwj_ref        = wiwj_ref      - Wi_ref   .* reshape(Wi_ref  , [n_grid(1) 1 3]);
wiwj_recon      = wiwj_recon    - Wi_recon .* reshape(Wi_recon, [n_grid(1) 1 3]);
% correlation between reconstruction and reference velocity
uiuj_recon_ref  = uiuj_recon_ref- Ui_recon .* reshape(Ui_ref  , [n_grid(1) 1 3]);
uiuj_correl     = uiuj_recon_ref ./ sqrt(uiuj_recon .* uiuj_ref);
uiuj_error_correl=(uiuj_recon_ref - uiuj_ref) ./ sqrt(uiuj_error .* uiuj_ref);
% correlation between reconstruction and reference velocity
wiwj_recon_ref  = wiwj_recon_ref- Wi_recon .* reshape(Wi_ref  , [n_grid(1) 1 3]);
wiwj_correl     = wiwj_recon_ref ./ sqrt(wiwj_recon .* wiwj_ref);
wiwj_error_correl=(wiwj_recon_ref - wiwj_ref) ./ sqrt(wiwj_error .* wiwj_ref);
% wall normal profile of RMS velocity error
ui_mse_profile  = profile_operator(ui_error_ms);
ui_rmse_profile = sqrt(ui_mse_profile);
% wall normal profile of RMS vorticity error
wi_mse_profile  = squeeze(mean(wi_error_ms, [2 3]));
wi_rmse_profile = sqrt(wi_mse_profile);
% wal normal profile of RMS VGT error
vgt_mse_profile = squeeze(mean(vgt_error_ms, [2 3]));
vgt_rmse_profile= sqrt(vgt_mse_profile);
% uncertainty in velocity
ui_uncertainty_profile = profile_operator(ui_uncertainty_mean);
% rms error per sample
ui_rmse_sample  = sqrt(ui_mse_sample);
% rms error, integrated over space
ui_mse_vav      = trapz(x1vec, ui_mse_profile, 1) / (x1vec(end) - x1vec(1));
ui_rmse_vav     = sqrt(ui_mse_vav);
ui_uncertainty_vav=trapz(x1vec, ui_uncertainty_profile, 1) / (x1vec(end) - x1vec(1));
wi_mse_vav      = trapz(x1vec, wi_mse_profile, 1) / (x1vec(end) - x1vec(1));
wi_rmse_vav     = sqrt(wi_mse_vav);
% cospectrum
CSD_recon_ref   = abs(PSD_recon_ref) ./ sqrt(PSD_ref .* PSD_recon);


%% report
fprintf('rms error in reconstruction:\n');
fprintf('   %6.3f %6.3f %6.3f\n', ui_rmse_vav);
fprintf('mean square velocity error:\n');
fprintf('   %6.3e + %6.3e + %6.3e = %6.3e\n', ui_mse_vav, sum(ui_mse_vav));
fprintf('mean square vorticity error:\n');
fprintf('   %6.3e + %6.3e + %6.3e = %6.3e\n', wi_mse_vav, sum(wi_mse_vav));

fprintf('mean square velocity error sampled on tracers:\n');
fprintf('   %6.3e + %6.3e + %6.3e = %6.3e (c.f. noise = %6.3e)\n', up_error_ms, sum(up_error_ms), sum(up_noise_ms));
fprintf('mean square acceleration error sampled on tracers:\n');
fprintf('   %6.3e + %6.3e + %6.3e = %6.3e (c.f. noise = %6.3e)\n', ap_error_ms, sum(ap_error_ms), sum(ap_noise_ms));

fprintf('standard uncertainty:\n');
fprintf('   %6.3f %6.3f %6.3f\n', sqrt(ui_uncertainty_vav));
fprintf('mean square uncertainty:\n');
fprintf('   %6.3e + %6.3e + %6.3e = %6.3e\n', ui_uncertainty_vav, sum(ui_uncertainty_vav));

%% save 
fprintf('saving to %s\n', stat_file);
save(stat_file, ...
    'src_dir', 'simname', 'recon_pat', 't_range', 'n_subdomain', 'dset', 'noiselevel', ...
    'domain_lim', 'domain', 'flow', ...
    'x1vec', 'x2vec', 'x3vec', 'x1m', 'x2m', 'x3m', 'n_grid', ...
    'xp', 'up', 'ui_ref', 'ui_recon', 'ui_error', 'ui_uncertainty', ...
    'n_p_recon', 'n_p_mean', 'rho_p_recon', 'rho_p_mean', ...
    'Ui_ref', 'Ui_recon', ...
    'Wi_ref', 'Wi_recon', ...
    'up_noise_ms', 'ap_noise_ms', ...
    'ap_error_ms', 'ap_error_mean', 'ap_ms', 'ap_ms_ref', ...
    'up_error_ms', 'up_error_mean', ...
    'p_ref_ms', 'p_recon_ms', 'p_error_ms', ...
    'ui_error_ms', 'ui_error_mean', 'ui_mse_vav', 'ui_rmse_vav', 'ui_mse_profile', 'ui_rmse_profile', ...
    'wi_error_ms', 'wi_error_mean', 'wi_mse_vav', 'wi_rmse_vav', 'wi_mse_profile', 'wi_rmse_profile', ...
    'vgt_error_ms', 'vgt_error_mean', 'vgt_mse_profile', 'vgt_rmse_profile', ...
    'ui_mse_sample', 'ui_rmse_sample', ...
    'ui_uncertainty_mean', 'ui_uncertainty_profile', 'ui_uncertainty_vav', ...
    'uiuj_recon', 'uiuj_ref', 'uiuj_recon_ref', 'uiuj_error', 'uiuj_correl', 'uiuj_error_correl', ...
    'wiwj_recon', 'wiwj_ref', 'wiwj_recon_ref', 'wiwj_error', 'uiuj_correl', 'uiuj_error_correl', ...
    'window', 'k_PSD', 'k2_PSD', 'k3_PSD', ...
    'PSD_error', 'PSD_recon', 'PSD_recon_ref', 'PSD_ref', ...
    'z_score_bins', 'z_score_edges', 'z_score_hist', 'z_score_pdf', 'z_score_ms');
fprintf('done\n');


%% compare uncertainty profile
figure(4);
clf;
plot(x1vec, ui_mse_profile, 'o-', 'DisplayName', 'MSE');
hold on;
plot(x1vec, ui_uncertainty_profile, 'x-', 'DisplayName', 'Uncertainty');
ylim([0 1].*ylim);
xlabel('Position $x$','interpreter','latex','fontsize',20)
ylabel('Velocity Error [m$^2$/s$^2$]','interpreter','latex','fontsize',20)
set(gca,'ticklabelinterpreter','latex','fontsize',20);
set(legend,'interpreter','latex','fontsize',20)
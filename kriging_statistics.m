%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
% evaluate statistics of Kriging reconstruction in different turbulent
% flows
addpath([pwd '/../shenfun/']);
makepath;

%% input parameters
dset            = 'hit';
if strcmp(dset, 'tcf')
    src_dir         = 'L:\shenfun\Re180\';
    simname         = 'Re180_128_192_192';
    recon_pat       = '%s/downsample%dx/t%06d/noise0/s%04d-500-test2.mat';
    recon_stat_pat  = '%s/downsample%dx/t%06d/noise0/kriging_statistics_500_test2.mat';
    t_range         = 50000;
    subdomain_range = 1:72;
    n_downsample    = 2;
elseif strcmp(dset, 'hit')
    src_dir         = 'L:\turtle\p512\';
    simname         = 'p512';
    recon_pat       = '%s/downsample%dx/t%06d/noise0/s%04d-t0.mat';
    recon_stat_pat  = '%s/downsample%dx/t%06d/noise0/kriging_statistics_t0.mat';
    %recon_pat       = '%s/downsample%dx/t%06d/noise1/s%04d/B00001.mat';
    %recon_stat_pat  = '%s/downsample%dx/t%06d/noise1/vicplus_statistics.mat';
    t_range         = 2^13-32;%16352;
    subdomain_range = 1:512;
    n_downsample    = 2;
    flow            = turtle_parameters([src_dir simname '.h5']);
else
    error('unrecgnised dataset %s', dset);
end

%% statistics 
stat_file       = sprintf(recon_stat_pat, src_dir, n_downsample, t_range);
fprintf('statistics will be saved to %s\n', stat_file);

%% load simulation parameters
% sim_file        = sprintf('%s/%s.h5', src_dir, simname);
% siminfo         = shenfun_read_parameters(sim_file);
% flow            = siminfo.flow;
% h               = flow.h;
% delta_nu        = flow.delta_nu;
% tau_w           = flow.tau_w;
% u_tau           = flow.u_tau;
% Uforce          = flow.Uforce;
% fprintf('reference simulation:\n');
% fprintf('domain      [%f,%f], [%f,%f], [%f,%f]\n', flow.domain);
% fprintf('timestep    %f\n', flow.dt);
%fprintf('iterations  %d : %d : %d\n', )

%% load prototype reconstruction
recon_file      = sprintf(recon_pat, src_dir, n_downsample, t_range(1), 1);
fprintf('loading prototype %s\n', recon_file);
ds              = load(recon_file);
% details of reference simulation
%flow            = ds.flow;
% grid
x1vec           = ds.x1vec;
x2vec           = ds.x2vec;
x3vec           = ds.x3vec;
domain          = ds.domain;
domain_lim      = ds.domain_lim;
n_grid          = [length(x1vec) length(x2vec) length(x3vec)];
dx2             = mean(diff(x2vec));
dx3             = mean(diff(x3vec));
[x1m,x2m,x3m]   = ndgrid(x1vec, x2vec, x3vec);

%% check for existence
n_timestep      = length(t_range);
n_subdomain     = length(subdomain_range);
sample_exists   = false(n_timestep, n_subdomain);
fprintf('Checking for existence of %d files...\n', numel(sample_exists));
for it = 1 : n_timestep
    for is = 1 : n_subdomain
        recon_file  = sprintf(recon_pat, src_dir, n_downsample, t_range(it), subdomain_range(is));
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
n_p_recon       = zeros(n_subdomain, n_timestep); % number of particles used per reconstruction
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
% vorticity
Wi_recon        = zeros([n_grid(1) 3]);             % mean vorticity profile, reconstruction
Wi_ref          = zeros([n_grid(1) 3]);             % mean vorticity profile, reference
wiwj_recon      = zeros([n_grid(1),3,3]);           % vorticity variance, reconstruction
wiwj_ref        = zeros([n_grid(1),3,3]);           % vorticity variance, reference
wiwj_recon_ref  = zeros([n_grid(1),3,3]);           % covariance between reference and reconstruction
wiwj_error      = zeros([n_grid(1),3,3]);           % vorticity error covariance
% PSD is evaluated along x2 axis, at different heights x1
PSD_recon       = zeros([n_grid(1:2),3]);
PSD_ref         = zeros([n_grid(1:2),3]);
PSD_recon_ref   = zeros([n_grid(1:2),3]);
PSD_error       = zeros([n_grid(1:2),3]);
k_PSD           = [0:ceil(n_grid(2)/2), ceil(-n_grid(2)/2+1):-1] / n_grid(2) * 2*pi/dx2;

for it = 1 : n_timestep
    %% iterate over subdomains
    trecon      = t_range(it);
    for s = subdomain_range
        %% load reconstruction from file
        recon_file  = sprintf(recon_pat, src_dir, n_downsample, trecon, s);
        fprintf('loading %s\n', recon_file);
        if exist(recon_file,'file') == 0
            warning('%s does not exist, skipping', recon_file);
            continue;
        end
        ds          = load(recon_file);
        flow        = ds.flow;
        % input to reconstruction
        n_p_recon(s,it) = ds.np(1);
        xp          = ds.xp{1};
        up          = ds.up{1};
        % output of reconstruction
        ui_recon    = ds.ui_recon;
        ui_ref      = ds.ui_ref;
        if isfield(ds, 'ui_uncertainty')
            ui_uncertainty=ds.ui_uncertainty;
        else
            ui_uncertainty=nan*ui_recon;
        end

        %% interpolate reconstruction if necessary
        if ~isequal(ds.x1vec,ds.x1ref) || ~isequal(ds.x2vec,ds.x2ref) || ~isequal(ds.x3vec,ds.x3ref)
            warning('interpolating reference');
            ui_ref = zeros(size(ui_recon));
            if strcmpi(dset,'tcf')% NaN for extrapolation?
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
        % error
        ui_error        = ui_recon - ui_ref;
        wi_error        = wi_recon - wi_ref;
        vgt_error       = vgt_recon - vgt_ref;
        % statistics of error terms
        vgt_error_mean  = vgt_error_mean+ vgt_error/n_samples;
        ui_error_mean   = ui_error_mean + ui_error/n_samples;
        ui_error_ms     = ui_error_ms   + ui_error.^2/n_samples;
        wi_error_mean   = wi_error_mean + wi_error/n_samples;
        wi_error_ms     = wi_error_ms   + wi_error.^2/n_samples;
        vgt_error_ms    = vgt_error_ms  + vgt_error.^2/n_samples;
        ui_mse_sample(s,:)= shiftdim(mean(ui_error.^2, [1 2 3]), 2);
        ui_uncertainty_mean=ui_uncertainty_mean + ui_uncertainty/n_samples;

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

        %% power spectral density
        uhat_ref        = fft(ui_ref, [], 2);
        uhat_recon      = fft(ui_recon, [], 2);
        uhat_error      = uhat_recon - uhat_ref;
        PSD_ref         = PSD_ref       + squeeze(mean(uhat_ref   .* conj(uhat_ref  ),3)) / n_samples;
        PSD_recon       = PSD_recon     + squeeze(mean(uhat_recon .* conj(uhat_recon),3)) / n_samples;
        PSD_recon_ref   = PSD_recon_ref + squeeze(mean(uhat_ref   .* conj(uhat_recon),3)) / n_samples;
        PSD_error       = PSD_error     + squeeze(mean(uhat_error .* conj(uhat_error),3)) / n_samples;
    end
end

%% finish off averaging
% number density of particles in reconstruction
rho_p_recon     = n_p_recon / prod(domain);
rho_p_mean      = mean(rho_p_recon);
n_p_mean        = mean(n_p_recon);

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
ui_mse_profile  = squeeze(mean(ui_error_ms, [2 3]));
ui_rmse_profile = sqrt(ui_mse_profile);
% wall normal profile of RMS vorticity error
wi_mse_profile  = squeeze(mean(wi_error_ms, [2 3]));
wi_rmse_profile = sqrt(wi_mse_profile);
% wal normal profile of RMS VGT error
vgt_mse_profile = squeeze(mean(vgt_error_ms, [2 3]));
vgt_rmse_profile= sqrt(vgt_mse_profile);
% uncertainty in velocity
ui_uncertainty_profile = squeeze(mean(ui_uncertainty_mean, [2 3]));
% rms error per sample
ui_rmse_sample  = sqrt(ui_mse_sample);
% rms error, integrated over space
ui_mse_vav      = trapz(x1vec, ui_mse_profile, 1) / (x1vec(end) - x1vec(1));
ui_rmse_vav     = sqrt(ui_mse_vav);
ui_uncertainty_vav=trapz(x1vec, ui_uncertainty_profile, 1) / (x1vec(end) - x1vec(1));
% cospectrum
CSD_recon_ref   = abs(PSD_recon_ref) ./ sqrt(PSD_ref .* PSD_recon);

%% report
fprintf('rms error in reconstruction:\n');
fprintf('   %6.3f %6.3f %6.3f\n', ui_rmse_vav);
fprintf('standard uncertainty:\n');
fprintf('   %6.3f %6.3f %6.3f\n', sqrt(ui_uncertainty_vav));

%% save 
fprintf('saving to %s\n', stat_file);
save(stat_file, ...
    'src_dir', 'simname', 'recon_pat', 't_range', 'n_subdomain', 'n_downsample', ...
    'domain_lim', 'domain', 'flow', ...
    'x1vec', 'x2vec', 'x3vec', 'x1m', 'x2m', 'x3m', 'n_grid', ...
    'xp', 'up', 'ui_ref', 'ui_recon', 'ui_error', 'ui_uncertainty', ...
    'n_p_recon', 'n_p_mean', 'rho_p_recon', 'rho_p_mean', ...
    'Ui_ref', 'Ui_recon', ...
    'Wi_ref', 'Wi_recon', ...
    'ui_error_ms', 'ui_error_mean', 'ui_mse_vav', 'ui_rmse_vav', ...
    'wi_error_ms', 'wi_error_mean', 'wi_mse_profile', 'wi_rmse_profile', ...
    'vgt_error_ms', 'vgt_error_mean', 'vgt_mse_profile', 'vgt_rmse_profile', ...
    'ui_mse_profile', 'ui_rmse_profile', 'ui_mse_sample', 'ui_rmse_sample', ...
    'ui_uncertainty_mean', 'ui_uncertainty_profile', 'ui_uncertainty_vav', ...
    'uiuj_recon', 'uiuj_ref', 'uiuj_recon_ref', 'uiuj_error', 'uiuj_correl', 'uiuj_error_correl', ...
    'wiwj_recon', 'wiwj_ref', 'wiwj_recon_ref', 'wiwj_error', 'uiuj_correl', 'uiuj_error_correl', ...
    'PSD_error', 'PSD_recon', 'PSD_recon_ref', 'PSD_ref', 'k_PSD');
fprintf('done\n');


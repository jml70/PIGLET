%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
% evaluate statistics of Kriging reconstruction in different turbulent
% flows
addpath([pwd '/../shenfun/']);
makepath;
addpath([pwd '/../misc'])

%% input parameters
flowtype            = 'hit';
windowfun           = @hann;
b_filter_ground_truth = false;
filter_support      = 17;
filter_width        = 0.0152;
% bins for z-score statistics
n_z_bins            = 200;
z_score_max         = 10;

if strcmp(flowtype, 'tcf')
    src_dir         = 'L:\shenfun\Re180\';
    simname         = 'Re180_128_192_192';
    dset            = 'downsample32x/noise1/360u/epoch5';
    recon_pat       = '%s/%s/t%06d/s%04d-uncertainty.mat';
    recon_stat_pat  = '%s/%s/kriging_statistics.mat';
    %recon_pat       = '%s/downsample%dx/t%06d/noise1/s%04d/B00001.mat';
    %recon_stat_pat  = '%s/downsample%dx/noise1/vicplus/kriging_statistics.mat';
    t_range         = 50000;
    subdomain_range = 1:72;
elseif strcmp(flowtype, 'hit')
    src_dir         = 'L:\turtle\p512\';
    simname         = 'p512';
    dset            = 'downsample8x/t016352/';
    recon_pat       = '%s/%s/../t%06d/noise3/s%04d-1.50h.mat';
    recon_stat_pat  = '%s/%s/noise3/kriging_statistics_1.50h.mat';
    %recon_pat       = '%s/%s/../t%06d/noise3/s%04d/B00001.mat';
    %recon_stat_pat  = '%s/%s/noise3/vicplus_statistics.mat';
    t_range         = 2^14-32;%16352;
    subdomain_range = 1:512;
    flow            = turtle_parameters([src_dir simname '.h5']);
else
    error('unrecgnised dataset %s', flowtype);
end

%% statistics 
stat_file       = sprintf(recon_stat_pat, src_dir, dset);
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
recon_file      = sprintf(recon_pat, src_dir, dset, t_range(1), subdomain_range(1));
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
        recon_file  = sprintf(recon_pat, src_dir, dset, t_range(it), subdomain_range(is));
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
% 2D PSD is evaluated along x2 and x3 axis, at different heights x1
PSD2_recon      = zeros([n_grid,3]);
PSD2_ref        = zeros([n_grid,3]);
PSD2_recon_ref  = zeros([n_grid,3]);
PSD2_error      = zeros([n_grid,3]);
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

for it = 1 : n_timestep
    %% iterate over subdomains
    trecon      = t_range(it);
    for s = subdomain_range
        %% load reconstruction from file
        recon_file  = sprintf(recon_pat, src_dir, dset, trecon, s);
        fprintf('loading %s\n', recon_file);
        if exist(recon_file,'file') == 0
            warning('%s does not exist, skipping', recon_file);
            continue;
        end
        ds          = load(recon_file);
        flow        = ds.flow;
        samples{it,s==subdomain_range} = ds;
        % input to reconstruction
        n_p_recon(s==subdomain_range,it) = ds.np(1);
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
        if any(isnan(ui_uncertainty(:)))
            warning('uncertainty is missing');
        end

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

        %% apply filter to reconstruction
        %figure(1);
        %clf;
        %nexttile;
        %imagesc(squeeze(ui_ref(8,:,:,2)));
        %axis equal tight xy;

        if b_filter_ground_truth
            %{
            %% define filter
            [k2m,k3m]= ndgrid(k2_PSD, k3_PSD);
            % spectral coherence model
            %H_filter = exp(-(abs(k2m/k2_cut) + abs(k3m/k3_cut)).^4);
            H_filter = exp(-(abs(k2m)+abs(k3m)).^2 / k_cut^2);
            %H_filter = exp(-(k2m.^2+k3m.^2)/k_cut^2);
            % sqrt because of definition of transfer function
            %H_filter = sqrt(H_filter);
            %% apply filter in Fourier space
            uhat_ref = fft(fft(ui_ref,[],2),[],3);
            uhat_filt= uhat_ref .* shiftdim(H_filter, -1);
            ui_ref   = ifft(ifft(uhat_filt,[],3),[],2,'symmetric');
            %}
            %% apply empirical filter
            ui_ref_prime= ui_ref - permute(Ui_ref0, [1 3 4 2]);
            ui_ref_filt = tensorprod(Gxx, ui_ref_prime, 2, 1);
            G_filt_x1   = fspecial('gaussian', [filter_support 1], filter_width/dx1);
            G_filt_x2   = fspecial('gaussian', [filter_support 1], filter_width/dx2);
            G_filt_x3   = fspecial('gaussian', [filter_support 1], filter_width/dx3);
            G_filt      = G_filt_x1(:) .* shiftdim(G_filt_x2,-1) .* shiftdim(G_filt_x3,-2);
            G_filt      = G_filt/sum(G_filt,'all');% normalise
            ui_ref      = imfilter(ui_ref, G_filt, 'symmetric');
        end

        %nexttile;
        %imagesc(squeeze(ui_ref(8,:,:,2)));
        %axis equal tight xy;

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

        %% power spectral density
        sz              = size(ui_ref);
        window          = windowfun(sz(2));
        uhat_ref        = fft(ui_ref   .* window(:)', [], 2);
        uhat_recon      = fft(ui_recon .* window(:)', [], 2);
        uhat_error      = uhat_recon - uhat_ref;
        PSD_ref         = PSD_ref       + squeeze(mean(uhat_ref   .* conj(uhat_ref  ),3)) / n_samples;
        PSD_recon       = PSD_recon     + squeeze(mean(uhat_recon .* conj(uhat_recon),3)) / n_samples;
        PSD_recon_ref   = PSD_recon_ref + squeeze(mean(uhat_ref   .* conj(uhat_recon),3)) / n_samples;
        PSD_error       = PSD_error     + squeeze(mean(uhat_error .* conj(uhat_error),3)) / n_samples;

        %% PSD in 2D
        window_x2       = reshape(windowfun(sz(2)), [1 sz(2) 1]);
        window_x3       = reshape(windowfun(sz(3)), [1 1 sz(3)]);
        window_x2x3     = window_x2 .* window_x3;
        uhat_ref        = fft(fft(ui_ref   .* window_x2x3, [], 2), [], 3);
        uhat_recon      = fft(fft(ui_recon .* window_x2x3, [], 2), [], 3);
        uhat_error      = fft(fft(ui_error .* window_x2x3, [], 2), [], 3);
        PSD2_ref        = PSD2_ref       + uhat_ref   .* conj(uhat_ref  ) / n_samples;
        PSD2_recon      = PSD2_recon     + uhat_recon .* conj(uhat_recon) / n_samples;
        PSD2_recon_ref  = PSD2_recon_ref + uhat_ref   .* conj(uhat_recon) / n_samples;
        PSD2_error      = PSD2_error     + uhat_error .* conj(uhat_error) / n_samples;
    end
end

%% finish off averaging
% sample array
samples        = samples(sample_exists);

% number density of particles in reconstruction
rho_p_recon     = n_p_recon / prod(domain);
rho_p_mean      = mean(rho_p_recon);
n_p_mean        = mean(n_p_recon);

%
Ui_ref0         = Ui_ref;
Ui_recon0       = Ui_recon;

profile_operator= @(f) squeeze(mean(f(:,2:end-1,2:end-1,:), [2 3]));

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
% cospectrum
CSD_recon_ref   = abs(PSD_recon_ref) ./ sqrt(PSD_ref .* PSD_recon);

%% iteratively optimise transfer function
% initial guess of transfer function in Fourier space
noise           = 1e-4;
n_k2            = 2*n_grid(2)-1;
n_k3            = 2*n_grid(3)-1;
Gxx             = zeros(n_grid(1), n_ref(1));
for ix1 = 1 : n_ref(1)
    Gxx(:,ix1)  = interp1(ds.x1ref, full(sparse(ix1,1,1,n_ref(1), 1)), ds.x1vec, 'linear', 0);
end
Gyz_four        = ones(n_k2,n_k3,3);
padmethod       = 'symmetric';

% find mean flow
ui_ref_mean     = 0;
ui_rec_mean     = 0;    
for s = 1 : n_samples
    ds          = samples{s};
    ui_ref_mean = ui_ref_mean + ds.ui_ref/n_samples;
    ui_rec_mean = ui_rec_mean + ds.ui_recon/n_samples;
end
% average over y-z
ui_ref_mean     = mean(ui_ref_mean, [2 3]);
ui_rec_mean     = mean(ui_rec_mean, [2 3]);

% iterate
fprintf('estimating transfer function...\n');
for n = []
    fprintf('iteration=%d\n',n);
    %% find transfer function in x1 direction
    Rxx_flt_flt     = 0;%zeros(n_ref(1) , n_ref(1) , 3);
    Rxx_flt_rec     = 0;%zeros(n_ref(1) , n_grid(1), 3);
    Rxx_rec_rec     = 0;%zeros(n_grid(1), n_grid(1), 3);
    n_sum           = n_samples * prod(n_ref(2:3));
        
    for s = 1 : n_samples
        % get velocity fluctuation
        ui_flt       = samples{s}.ui_ref  - ui_ref_mean;
        ui_rec       = samples{s}.ui_recon- ui_rec_mean;
        % apply transfer function to reference field in y and z direction
        ui_flt_four  = fft(fft(ui_flt, n_k2, 2), n_k3, 3);          % Fourier transform in y-z plane
        ui_flt_four  = ui_flt_four .* shiftdim(Gyz_four, -1);   % Transfer function
        ui_flt       = ifft(ifft(ui_flt_four, [], 2), [], 3, 'symmetric');
        ui_flt       = ui_flt(:,1:n_grid(2),1:n_grid(3),:);
        % find correlation
        ui_flt       = reshape(permute(ui_flt, [1 4 2 3]), size(ui_flt,1), []);
        ui_rec       = reshape(permute(ui_rec, [1 4 2 3]), size(ui_rec,1), []);
        Rxx_flt_flt  = Rxx_flt_flt + ui_flt * ui_flt' / n_sum;
        Rxx_flt_rec  = Rxx_flt_rec + ui_flt * ui_rec' / n_sum;
        Rxx_rec_rec  = Rxx_rec_rec + ui_rec * ui_rec' / n_sum;
    end
    Rxx_flt_flt     = Rxx_flt_flt + eye(size(Rxx_flt_flt,1))*noise;
    Gxx             = (pinv(Rxx_flt_flt) * Rxx_flt_rec)';
    Rxx_eigs        = eig(Rxx_flt_flt);
    fprintf('min(eig(Rxx_flt)) = %g, max(eig(Rxx_flt)) = %g\n', min(Rxx_eigs), max(Rxx_eigs));

    %% find transfer function in x2,x3 direction
    Ryz_flt_flt     = 0;
    Ryz_flt_rec     = 0;
    Ryz_rec_rec     = 0;
    for s = 1 : n_samples
        % get velocity fluctuation
        ui_flt      = samples{s}.ui_ref  - ui_ref_mean;
        ui_rec      = samples{s}.ui_recon- ui_rec_mean;
        % apply tranfer function to reference field in x direction
        ui_flt      = pagemtimes(Gxx, ui_flt);
        % pad with symmetric 
        ui_flt      = padarray(ui_flt, [0 n_k2-n_grid(2) n_k3-n_grid(3) 0], padmethod, 'post');
        ui_rec      = padarray(ui_rec, [0 n_k2-n_grid(2) n_k3-n_grid(3) 0], padmethod, 'post');
        % Fourier transform in y-z plane
        ui_flt_four = fft(fft(ui_flt, n_k2, 2), n_k3, 3);
        ui_rec_four = fft(fft(ui_rec, n_k2, 2), n_k3, 3);
        % compute 
        Ryz_flt_flt = Ryz_flt_flt + squeeze(mean(ui_flt_four .* conj(ui_flt_four), [1 4])) / n_samples;
        Ryz_flt_rec = Ryz_flt_rec + squeeze(mean(ui_flt_four .* conj(ui_rec_four), [1 4])) / n_samples;
        Ryz_rec_rec = Ryz_rec_rec + squeeze(mean(ui_rec_four .* conj(ui_rec_four), [1 4])) / n_samples;
    end
    coherence       = abs(Ryz_flt_rec).^2./(Ryz_flt_flt.*Ryz_rec_rec);
    Gyz_four        = abs(Ryz_flt_rec) ./ Ryz_flt_flt;

    %% find residual after filtering
    ui_flt_err_mean  = 0;
    ui_flt_err_ms    = 0;
    
    for s = 1 : n_samples
        % get velocity fluctuation
        ui_flt       = samples{s}.ui_ref  - ui_ref_mean;
        % apply tranfer function to reference field in x direction
        %ui_flt      = pagemtimes(permute(Gxx, [1 2 4 3]), ui_flt);
        ui_flt      = reshape(permute(ui_flt, [1 4 2 3]), n_ref(1), 3, n_ref(2), n_ref(3));
        ui_flt      = pagemtimes(Gxx, ui_flt);
        ui_flt      = permute(reshape(ui_flt, [n_grid(1) size(ui_flt,[2 3 4])]), [1 3 4 2]);
        % pad with symmetric 
        ui_flt      = padarray(ui_flt, [0 n_k2-n_grid(2) n_k3-n_grid(3) 0], padmethod, 'post');
        % apply transfer function to reference field in y and z direction
        ui_flt_four  = fft(fft(ui_flt, n_k2, 2), n_k3, 3);          % Fourier transform in y-z plane
        ui_flt_four  = ui_flt_four .* shiftdim(Gyz_four, -1);   % Transfer function
        ui_flt       = ifft(ifft(ui_flt_four, [], 2), [], 3, 'symmetric');
        ui_flt       = ui_flt(:,1:n_grid(2),1:n_grid(3),:);
        % permute back
        ui_flt       = reshape(ui_flt, [n_grid 3]);
        % add mean flow back
        ui_rec       = samples{s}.ui_recon - ui_rec_mean;
        % find error compared to filtered velocity
        ui_flt_err   = ui_flt - ui_rec;
        ui_flt_err_mean=ui_flt_err_mean + ui_flt_err   / n_samples;
        ui_flt_err_ms= ui_flt_err_ms    + ui_flt_err.^2/ n_samples;
    end
    ui_flt_mse_profile= profile_operator(ui_flt_err_ms);
    ui_flt_mse_vav   = trapz(x1vec, ui_flt_mse_profile, 1) / (x1vec(end) - x1vec(1));

    %% report
    fprintf('it=%d, mse=%g\n', n, sum(ui_flt_mse_vav));
end

%% report
fprintf('rms error in reconstruction:\n');
fprintf('   %6.3f %6.3f %6.3f\n', ui_rmse_vav);
fprintf('mean square error:\n');
fprintf('   %6.3e + %6.3e + %6.3e = %0.3g\n', ui_mse_vav, sum(ui_mse_vav));
% fprintf('mean square error after filtering:\n');
% fprintf('   %6.3e + %6.3e + %6.3e = %0.3g\n', ui_flt_mse_vav, sum(ui_flt_mse_vav));

fprintf('standard uncertainty:\n');
fprintf('   %6.3f %6.3f %6.3f\n', sqrt(ui_uncertainty_vav));
fprintf('mean square uncertainty:\n');
fprintf('   %6.3e + %6.3e + %6.3e = %0.3g\n', ui_uncertainty_vav, sum(ui_uncertainty_vav));

%% save 
fprintf('saving to %s\n', stat_file);
save(stat_file, ...
    'src_dir', 'simname', 'recon_pat', 't_range', 'n_subdomain', 'dset', ...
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
    'window', 'window_x2', 'window_x3', 'window_x2x3', 'k_PSD', 'k2_PSD', 'k3_PSD', ...
    'PSD_error', 'PSD_recon', 'PSD_recon_ref', 'PSD_ref', ...
    'PSD2_error', 'PSD2_recon', 'PSD2_recon_ref', 'PSD2_ref', ...
    'z_score_bins', 'z_score_edges', 'z_score_hist', 'z_score_pdf', 'z_score_ms');%, ...
%    'Rxx_flt_flt', 'Rxx_flt_rec', 'Rxx_rec_rec',  ...
%    'Ryz_flt_flt', 'Ryz_flt_rec', 'Ryz_rec_rec');
fprintf('done\n');

return;

%% transfer function
figure(3);
clf;

layout=tiledlayout(1,2);

for c = 1 %: 3
    nexttile;
    S1 = pcolor(x1vec,x1ref,Gxx(:,:,c)');
    set(S1,'EdgeColor','none','FaceColor','interp')
    axis equal tight xy;
    colorbar;
    legstr=sprintf('G_{%d%d}',c,c);
    title(legstr);
end

for c = 1 
    nexttile;
    imagesc(fftshift(abs(Gyz_four(:,:,c)')));
    axis equal tight xy;
    colorbar;
    legstr=sprintf('G_{%d%d}',c,c);
    title(legstr)
end

%% compare uncertainty profile
figure(4);
clf;
plot(x1vec, ui_flt_mse_profile, 'o-');
hold on;
plot(x1vec, ui_uncertainty_profile, 'x-');

%%
figure(2);
clf;

layout=tiledlayout(2,2);

nexttile
S1 = pcolor(x2vec, x1vec, ui_rec(:,:,9,2));
set(S1,'EdgeColor','None');
axis equal tight xy
colorbar;
title('Reconstruction')
colorbar;

nexttile
S2 = pcolor(x2vec, x1vec, ui_flt(:,:,9,2));
set(S2,'EdgeColor','None');
axis equal tight xy
title('Filtered')
colorbar;

nexttile
S3 = pcolor(x2vec, x1vec, ui_flt_err(:,:,9,2));
set(S3,'EdgeColor','None');
axis equal tight xy
title('Error');
colorbar;



%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
% evaluate statistics of gaussian process regression reconstruction 
% of the flow behind a square prism
addpath([pwd '/../../']);
addpath([pwd '/../../../misc']);
%makepath;
%% input parameters
% bins for z-score statistics
n_z_bins            = 200;
z_score_max         = 10;

src_dir             = 'L:\ptvdata\SquarePrism\';

recon_pat           = '%s/%s/t%05d-nonlin.mat';
recon_stat_pat      = '%s/%s/nonlin_statistics.mat';
dset                = 'DS10_FP10/120L25/epoch5/';
sample_range        = 1:120;

% dset                = 'DS90_FP10/';
% recon_stat_pat      = '%s/%s/VIC/statistics.mat';
% recon_pat           = '%s/%s/t%05d/VIC/B00001.mat';

% maximum error, voxel
u_max_error_vx      = inf; % 

%% create flow object
flow.U0             = 150; % freestream velocity, mm/s
flow.nu             = 1; % kinematic viscosity, mm^2/s
flow.H              = 50; % prism height, mm

%% statistics 
stat_file       = sprintf(recon_stat_pat, src_dir, dset);
fprintf('statistics will be saved to %s\n', stat_file);

%% load prototype reconstruction
recon_file      = sprintf(recon_pat, src_dir, dset, sample_range(1));
fprintf('loading prototype %s\n', recon_file);
ds              = load(recon_file);
% grid
x1vec           = ds.x1vec;
x2vec           = ds.x2vec;
x3vec           = ds.x3vec;
domain          = ds.domain;
domain_lim      = ds.domain_lim;
n_grid          = [length(x1vec) length(x2vec) length(x3vec)];
dx1             = mean(diff(x1vec));
dx2             = mean(diff(x2vec));
dx3             = mean(diff(x3vec));
[x1m,x2m,x3m]   = ndgrid(x1vec, x2vec, x3vec);

% set error threshold
mm_per_vx       = ds.domain(1) / ds.domain_vx(1);
u_max_error     = u_max_error_vx * mm_per_vx / ds.dt;
fprintf('maximum error threshold is %0.2f mm/s\n', u_max_error);

%% check for existence
n_samples       = length(sample_range);
sample_exists   = false(1, n_samples);
fprintf('Checking for existence of %d files...\n', numel(sample_exists));
for is = 1 : n_samples
    recon_file  = sprintf(recon_pat, src_dir, dset, sample_range(is));
    if exist(recon_file, 'file')
        sample_exists(is)=true;
    else
        warning('%s does not exist', recon_file);
    end
end
fprintf('found %d / %d\n', nnz(sample_exists), n_samples);
% update range with available data
sample_range    = find(sample_exists);
n_samples       = nnz(sample_exists);

%% iterate over timesteps

% initialise memory for statistics
n_p_recon       = zeros(n_samples, 1); % number of particles used per reconstruction
n_p_cross       = zeros(n_samples, 1); % number of particles used for cross-validation
Ui_mean         = zeros([n_grid 3]);   % mean velocity field, reconstruction
uiuj_mean       = zeros([n_grid,3,3]); % Reynolds stress, reconstruction
ui_uncertainty_mean=zeros([n_grid 3]); % mean uncertainty
ui_mse_sample   = zeros(3,n_samples);  % mean square cross-validation error per sample 
ap_residual_ms  = zeros(3,n_samples);  % mean square acceleration residual, sampled on particle
cv_uncertainty_sample=zeros(3,n_samples);% mean cross-validation uncertainty per sample

% histogram bins for seeding concentration and cross-validation statistics
e2b             = @(x)1/2*(x(1:end-1)+x(2:end));
x1bins          = e2b(x1vec);
x2bins          = e2b(x2vec);
x3bins          = e2b(x3vec);
% 1D histograms
x1hist          = zeros(1,n_grid(1)-1);
x2hist          = zeros(1,n_grid(2)-1);
x3hist          = zeros(1,n_grid(3)-1);
% 2D histograms
x1x2hist        = zeros(n_grid([1 2])-1);
x1x3hist        = zeros(n_grid([1 3])-1);
x2x3hist        = zeros(n_grid([2 3])-1);
% 2D error maps
x1x2_error_hist = zeros(n_grid([1 2])-1);
x1x3_error_hist = zeros(n_grid([1 3])-1);
x2x3_error_hist = zeros(n_grid([2 3])-1);
uiuj_error_x1x2h= zeros([n_grid([1 2])-1 3 3]);
uiuj_error_x1x3h= zeros([n_grid([1 3])-1 3 3]);
uiuj_error_x2x3h= zeros([n_grid([2 3])-1 3 3]);
mean_error_x1x2h= zeros([n_grid([1 2])-1 3]);
mean_error_x1x3h= zeros([n_grid([1 3])-1 3]);
mean_error_x2x3h= zeros([n_grid([2 3])-1 3]);

% z-score
z_score_edges   = linspace(-1, 1, n_z_bins+1) * z_score_max;
z_score_bins    = 1/2*(z_score_edges(1:end-1) + z_score_edges(2:end));
z_score_hist    = zeros(n_z_bins, 3);
z_score_ms      = zeros(1,3);                % mean z-score variance

% big array of cross validation data
u_cross_ref_ary = cell(1,n_samples);
u_cross_recon_ary=cell(1,n_samples);

for sidx = 1 : n_samples
    %% load reconstruction from file
    recon_file  = sprintf(recon_pat, src_dir, dset, sample_range(sidx));
    fprintf('loading %s\n', recon_file);
    if exist(recon_file,'file') == 0
        warning('%s does not exist, skipping', recon_file);
        continue;
    end
    ds          = load(recon_file);
    % fix
    %ds.ap{1}    = nan(size(ds.up{1}));
    % input to reconstruction
    xp          = ds.xp{1};
    up          = ds.up{1};
    ap          = ds.ap{1};
    n_p_recon(sidx) = size(xp,2);
    % acceleration cross-validation
    if ~isfield(ds, 'ap_recon')
        ds.ap_recon = nan(size(ds.up{1}));
    end
    ap_recon    = ds.ap_recon;
    ap_residual = ap - ap_recon;
    % cross-validation
    n_cross     = size(ds.x_cross,2);
    x_cross     = ds.x_cross;
    u_cross_recon= ds.u_cross_recon;
    u_cross_ref  = ds.u_cross_ref;
    n_p_cross(sidx) = n_cross;
    % output of reconstruction
    ui_recon    = ds.ui_recon;
    ui_uncertainty=ds.ui_uncertainty;

    if ~isfield(ds,'u_cross_uncertainty')
        warning('uncertainty is missing');
        ds.u_cross_uncertainty = nan(size(u_cross_recon));
    end
    if ~isfield(ds, 'velNoiseVariance')
        ds.velNoiseVariance = ds.noiseVariance;
    end
    noise_variance  = ds.velNoiseVariance;

    %% histogram of input data
    x1hist          = x1hist  + histcounts(xp(1,:), x1vec);
    x2hist          = x2hist  + histcounts(xp(2,:), x2vec);
    x3hist          = x3hist  + histcounts(xp(3,:), x3vec);
    x1x2hist        = x1x2hist+ histcounts2(xp(1,:), xp(2,:), x1vec, x2vec);
    x1x3hist        = x1x3hist+ histcounts2(xp(1,:), xp(3,:), x1vec, x3vec);
    x2x3hist        = x2x3hist+ histcounts2(xp(2,:), xp(3,:), x2vec, x3vec);

    %% evaluate error
    u_cross_error   = u_cross_recon - u_cross_ref;
    b_cross_ghost   = sum(u_cross_error.^2, 1) > u_max_error^2;
    %b_cross_ghost   = x_cross(2,:) < 150;
    %b_cross_ghost = x_cross(3,:)<-50 | x_cross(3,:)>15;
    %b_cross_ghost = x_cross(1,:)<-100 | x_cross(1,:)>80;
    n_ghost         = nnz(b_cross_ghost);
    
    % reject particles which are probably ghosts due to very large error
    x_cross         = x_cross(:, ~b_cross_ghost);
    u_cross_ref     = u_cross_ref(:, ~b_cross_ghost);
    u_cross_recon   = u_cross_recon(:, ~b_cross_ghost);
    u_cross_error   = u_cross_recon - u_cross_ref;
    u_cross_uncertainty= ds.u_cross_uncertainty(:, ~b_cross_ghost);
    fprintf('   rejected %d ghost particles out of %d during cross-validation (%0.2f%%)\n', n_ghost, n_cross, n_ghost/n_cross*100);
    
    % store error
    u_cross_ref_ary{sidx} = u_cross_ref;
    u_cross_recon_ary{sidx} = u_cross_recon;

    %% evaluate cross-validation statistics
    % accumulate statistics of error in histogram bins
    [~,~,ix1b]      = histcounts(x_cross(1,:), x1vec);
    [~,~,ix2b]      = histcounts(x_cross(2,:), x2vec);
    [~,~,ix3b]      = histcounts(x_cross(3,:), x3vec);
    ok              = ix1b >= 1 & ix1b < length(x1vec) ...
                    & ix2b >= 1 & ix2b < length(x2vec) ...
                    & ix3b >= 1 & ix3b < length(x3vec);
    ix1b            = ix1b(ok);
    ix2b            = ix2b(ok);
    ix3b            = ix3b(ok);
    n_ok            = nnz(ok);
    x1x2_error_hist = x1x2_error_hist + accumarray([ix1b(:) ix2b(:)], ones(n_ok,1), n_grid([1 2])-1);
    x1x3_error_hist = x1x3_error_hist + accumarray([ix1b(:) ix3b(:)], ones(n_ok,1), n_grid([1 3])-1);
    x2x3_error_hist = x2x3_error_hist + accumarray([ix2b(:) ix3b(:)], ones(n_ok,1), n_grid([2 3])-1);
    for i = 1 : 3
        %% mean error
        mean_error_x1x2h(:,:,i) = mean_error_x1x2h(:,:,i) ...
            + accumarray([ix1b(:) ix2b(:)], u_cross_error(i,ok)', n_grid([1 2])-1);
        mean_error_x1x3h(:,:,i) = mean_error_x1x3h(:,:,i) ...
            + accumarray([ix1b(:) ix3b(:)], u_cross_error(i,ok)', n_grid([1 3])-1);
        mean_error_x2x3h(:,:,i) = mean_error_x2x3h(:,:,i) ...
            + accumarray([ix2b(:) ix3b(:)], u_cross_error(i,ok)', n_grid([2 3])-1);
        
        %% error covariance
        for j = 1 : 3
            % error and its covariance
            uiuj    = u_cross_error(i,:) .* u_cross_error(j,:);
            uiuj_error_x1x2h(:,:,i,j) = uiuj_error_x1x2h(:,:,i,j) ...
                + accumarray([ix1b(:) ix2b(:)], uiuj(ok)', n_grid([1 2])-1);
            uiuj_error_x1x3h(:,:,i,j) = uiuj_error_x1x3h(:,:,i,j) ...
                + accumarray([ix1b(:) ix3b(:)], uiuj(ok)', n_grid([1 3])-1);
            uiuj_error_x2x3h(:,:,i,j) = uiuj_error_x2x3h(:,:,i,j) ...
                + accumarray([ix2b(:) ix3b(:)], uiuj(ok)', n_grid([2 3])-1);
        end
    end

    % average over all cross-validation points for this sample
    ui_mse_sample(:,sidx)= mean(u_cross_error.^2,2);
    ap_residual_ms(:,sidx)= mean(ap_residual.^2,2);

    %% normalised error score   
    % uncertainty in cross-validation data
    v_cross_uncertainty = u_cross_uncertainty + ds.velNoiseVariance;
    % evaluated on a per-component basis
    for c = 1 : 3
        z_score             = u_cross_error(c,:) ./ sqrt(max(0,v_cross_uncertainty(c,:)));
        z_score_hist(:,c)   = z_score_hist(:,c) + histcounts(z_score, z_score_edges)';
        z_score_ms(c)       = z_score_ms(c)+ mean(z_score.^2) / n_samples;
    end
    cv_uncertainty_sample(:,sidx) = mean(v_cross_uncertainty,2);

    %% mean flow statistics
    Ui_mean        = Ui_mean      + ui_recon / n_samples;
    uiuj_mean      = uiuj_mean    + ui_recon .* permute(ui_recon, [1 2 3 5 4]) / n_samples;
    ui_uncertainty_mean=ui_uncertainty_mean + ui_uncertainty/n_samples;
end
u_cross_ref     = cell2mat(u_cross_ref_ary);
u_cross_recon   = cell2mat(u_cross_recon_ary);
u_cross_error   = u_cross_recon-u_cross_ref;

%% finish off averaging
% number density of particles
x1density       = (x1hist./diff(x1vec)) / n_samples;
x2density       = (x2hist./diff(x2vec)) / n_samples;
x3density       = (x3hist./diff(x3vec)) / n_samples;
x1x2density     = (x1x2_error_hist + x1x2hist) ./ (diff(x1vec(:)) .* diff(x2vec)) / n_samples;
x1x3density     = (x1x3_error_hist + x1x3hist) ./ (diff(x1vec(:)) .* diff(x3vec)) / n_samples;
x2x3density     = (x2x3_error_hist + x2x3hist) ./ (diff(x2vec(:)) .* diff(x3vec)) / n_samples;
% average cross-validation error
ui_mse          = mean(ui_mse_sample,2);
ap_mse          = mean(ap_residual_ms,2);
cv_uncertainty_mean=mean(cv_uncertainty_sample,2);
ui_rmse         = sqrt(ui_mse);
ui_uncertainty_vav=squeeze(mean(ui_uncertainty_mean, [1 2 3]));
% histograms of cross-validation error
mean_error_x1x2 = mean_error_x1x2h ./ x1x2_error_hist;
mean_error_x1x3 = mean_error_x1x3h ./ x1x3_error_hist;
mean_error_x2x3 = mean_error_x2x3h ./ x2x3_error_hist;
uiuj_error_x1x2 = uiuj_error_x1x2h ./ x1x2_error_hist;
uiuj_error_x1x3 = uiuj_error_x1x3h ./ x1x3_error_hist;
uiuj_error_x2x3 = uiuj_error_x2x3h ./ x2x3_error_hist;

% number density of particles in reconstruction
n_p_mean        = mean(n_p_recon);
n_p_total       = n_p_recon + n_p_cross;
rho_p_recon     = n_p_recon / prod(domain);
rho_p_mean      = mean(rho_p_recon);
rho_p_total     = mean(n_p_total) / prod(domain);

% PDF of z-score
z_score_pdf     = z_score_hist ./ midpoint(z_score_edges, z_score_hist, 1);
% Reynolds stress
uiuj_mean       = uiuj_mean    - Ui_mean .* reshape(Ui_mean, [n_grid 1 3]);

%% report
mm_per_vx = ds.domain(1)/ds.domain_vx(1);

fprintf('rms error in reconstruction:\n');
fprintf('   %6.3f %6.3f %6.3f\n', ui_rmse);
fprintf('   %6.3f %6.3f %6.3f vx\n', ui_rmse / mm_per_vx * ds.dt);
fprintf('mean square error:\t\t');
fprintf('   %6.1f + %6.1f + %6.1f = %0.3g\n', ui_mse, sum(ui_mse));
fprintf('predicted uncertainty:\t\t');
fprintf('   %6.1f + %6.1f + %6.1f = %0.3g\n', cv_uncertainty_mean, sum(cv_uncertainty_mean));
fprintf('model noise:\t\t\t');
fprintf('   %6.1f + %6.1f + %6.1f = %0.3g\n', ds.velNoiseVariance, sum(ds.velNoiseVariance));

fprintf('standard uncertainty:\t\t');
fprintf('   %6.3f %6.3f %6.3f\n', sqrt(ui_uncertainty_vav));
fprintf('mean square uncertainty:\t');
fprintf('   %6.1f + %6.1f + %6.1f = %0.3g\n', ui_uncertainty_vav, sum(ui_uncertainty_vav));

%% save 
stat_dir = fileparts(stat_file);
if exist(stat_dir, 'dir') == 0
    mkdir(stat_dir);
end
fprintf('saving to %s\n', stat_file);
save(stat_file, ...
    'src_dir', 'recon_pat', 'n_samples', 'sample_range', 'dset', ...
    'domain_lim', 'domain', 'flow', 'ds', ...
    'x1vec', 'x2vec', 'x3vec', 'x1m', 'x2m', 'x3m', 'n_grid', ...
    'xp', 'up', 'x_cross', 'u_cross_ref', 'u_cross_recon', ...
    'ui_recon', 'ui_uncertainty', 'cv_uncertainty_mean', ...
    'Ui_mean', 'uiuj_mean', 'ui_uncertainty_mean', 'noise_variance', ...
    'n_p_recon', 'n_p_mean', 'n_p_cross', 'n_p_total', 'rho_p_recon', 'rho_p_mean', 'rho_p_total', ...
    'ui_mse', 'ui_rmse', 'ui_uncertainty_vav', 'ui_mse_sample', ...
    'ap_mse', 'ap_residual_ms', ...
    'x1hist', 'x2hist', 'x3hist', ...
    'x1density', 'x2density', 'x3density', ...
    'x1x2hist', 'x1x3hist', 'x2x3hist', ...
    'x1x2density', 'x1x3density', 'x2x3density', ...
    'mean_error_x1x2', 'mean_error_x1x3', 'mean_error_x2x3', ...
    'uiuj_error_x1x2', 'uiuj_error_x1x3', 'uiuj_error_x2x3', ...
    'x1x2_error_hist', 'x1x3_error_hist', 'x2x3_error_hist', ...
    'z_score_bins', 'z_score_edges', 'z_score_hist', 'z_score_pdf', 'z_score_ms');%, ...
fprintf('done\n');


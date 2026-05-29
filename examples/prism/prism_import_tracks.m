%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% import tracks from DaVis
addpath([pwd '/../../'])
makepath;

%% input parameters
src_dir         = 'L:\ptvdata\SquarePrism\DS50\';
dst_dir         = 'L:\ptvdata\SquarePrism\DS50_TR10\';
src_pat         = '%s/t%05d.mat';
dst_pat         = '%s/t%05d.mat';

sample_range    = 1:120;%1:72;
tidx            = 10;
f_cutoff        = 6;   % ENBW cutoff frequency for spline filter

new_domain_lim_vx= [96.0, 96.0, -352.0; 2016.0, 1296.0, 128.0];
P               = [0 1 0; 1 0 0; 0 0 1];

%% check destination
if exist(dst_dir,'dir') == 0
    mkdir(dst_dir);
end

%% iterate
n_samples       = length(sample_range);
tic;
for sidx = 1 : n_samples
    %% load tracks from file
    s           = sample_range(sidx);
    src_file    = sprintf(src_pat, src_dir, s);
    fprintf('load %s\n', src_file);
    ds          = load(src_file);
    ds0         = ds;
    
    %% differentiate
    [xp,up,ap]              = differentiate_tracks(ds.t, ds.id, ds.xp, f_cutoff);
    [xp_ref,up_ref,ap_ref]  = differentiate_tracks(ds.t, ds.id_ref, ds.xp_ref, f_cutoff);
    id          = ds.id;
    id_ref      = ds.id_ref;

    %% clip particles outside of domain
    scale           = ds.domain ./ ds.domain_vx;
    ds.domain_lim   = (new_domain_lim_vx - ds.domain_lim_vx(1,:)) .* scale ...
                    + ds.domain_lim(1,:);
    ds.domain_lim_vx= new_domain_lim_vx;
    ds.domain       = ds.domain_lim(2,:) - ds.domain_lim(1,:);
    ds.domain_vx    = ds.domain_lim_vx(2,:) - ds.domain_lim_vx(1,:);
    n_t         = length(ds.t);
    for it = 1 : n_t
        % select data inside bound
        inside      = all(xp{it} > ds.domain_lim(1,:)' & xp{it} < ds.domain_lim(2,:)', 1);
        xp{it}      = P * xp{it}(:,inside);
        up{it}      = P * up{it}(:,inside);
        ap{it}      = P * ap{it}(:,inside);
        id{it}      = id{it}(1,inside);
        % reference inside bound
        inside      = all(xp_ref{it} > ds.domain_lim(1,:)' & xp_ref{it} < ds.domain_lim(2,:)', 1);
        xp_ref{it}  = P * xp_ref{it}(:,inside);
        up_ref{it}  = P * up_ref{it}(:,inside);
        ap_ref{it}  = P * ap_ref{it}(:,inside); 
        id_ref{it}  = id_ref{it}(1,inside);
    end
    ds.domain   = ds.domain * P;
    ds.domain_lim=ds.domain_lim * P;
    ds.domain_vx= ds.domain_vx * P;
    ds.domain_lim_vx = ds.domain_lim_vx * P;

    %% save
    dst_file    = sprintf(dst_pat, dst_dir, s);
    fprintf('saving to %s\n', dst_file);
    ds.tstep0   = ds.tstep(tidx);
    ds.t0       = ds.t(tidx);
    ds.xp       = xp(tidx);
    ds.up       = up(tidx);
    ds.ap       = ap(tidx);
    ds.id       = id(tidx);
    ds.np       = size(ds.xp{1},2);
    ds.xp_ref   = xp_ref(tidx);
    ds.up_ref   = up_ref(tidx);
    ds.ap_ref   = ap_ref(tidx);
    ds.id_ref   = id_ref(tidx);
    ds.np_ref   = size(ds.xp_ref{1},2);
    ds.f_cutoff = f_cutoff;
    save(dst_file, '-fromstruct', ds);
    toc;
end

%% show a sample
uscale= 2;
ascale= 5;

figure(1);
clf;
plot3(xp{tidx}(1,:), xp{tidx}(2,:), xp{tidx}(3,:), 'k.')
hold on;
plot3(xp_ref{tidx}(1,:), xp_ref{tidx}(2,:), xp_ref{tidx}(3,:), 'r.')

quiver3(xp{tidx}(1,:), xp{tidx}(2,:), xp{tidx}(3,:), up{tidx}(1,:), up{tidx}(2,:), up{tidx}(3,:), uscale, 'k');
quiver3(xp_ref{tidx}(1,:), xp_ref{tidx}(2,:), xp_ref{tidx}(3,:), up_ref{tidx}(1,:), up_ref{tidx}(2,:), up_ref{tidx}(3,:), uscale, 'r');
%quiver3(xp{tidx}(1,:), xp{tidx}(2,:), xp{tidx}(3,:), ap{tidx}(1,:), ap{tidx}(2,:), 0*ap{tidx}(3,:), ascale, 'r');

axis equal tight xy;
view(3);

xlim(ds.domain_lim(:,1));
ylim(ds.domain_lim(:,2));
zlim(ds.domain_lim(:,3));

return
%% compute fitting error statistics on last set of tracks
ds=ds0;
pos_err_ms      = 0;
acc_ms          = 0;
vel_ms          = 0;
n_sum           = 0;
for tidx = 1 : length(xp)
    pos_err     = ds0.xp{tidx} - xp{tidx};
    pos_err_ms  = pos_err_ms + sum(pos_err.^2,2);
    acc_ms      = acc_ms     + sum(ap{tidx}.^2,2);
    vel_ms      = vel_ms     + sum(up{tidx}.^2,2);
    n_sum       = n_sum + size(pos_err,2);
end
pos_err_ms      = pos_err_ms / n_sum;
acc_ms          = acc_ms / n_sum;
vel_ms          = vel_ms / n_sum;
pos_err_rms     = sqrt(pos_err_ms);

scale_mm_to_vx  = ds.domain_vx ./ ds.domain;
fprintf('   rms position error: %0.3f %0.3f %0.3f mm\n', pos_err_rms);
fprintf('                       %0.3f %0.3f %0.3f vx\n', pos_err_rms(:).*scale_mm_to_vx(:));
fprintf('   rms velocity:       %0.2f %0.2f %0.2f mm/s\n', sqrt(vel_ms));
fprintf('   rms acceleration:   %0.2f %0.2f %0.2f mm/s\n', sqrt(acc_ms));


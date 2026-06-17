%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% import davis VIC# reconstructions back into MATLAB format

% replace this with the path to your readimx installation
addpath([pwd '/../../../readimx-v2.1.9-win64/']);

%% input parameters
src_dir         = 'L:\ptvdata\SquarePrism\DS90_FP11\';
src_pat         = '%s/t%05d.mat';
vc7_pat         = '%s/t%05d/VIC/B00001.vc7';
dst_pat         = '%s/t%05d/VIC/B00001.mat';

sample_range    = 1:120;%1:72;

%% iterate
for s = sample_range
    %% load reference reconstruction
    ref_file        = sprintf(src_pat, src_dir, s);
    fprintf('loading reference %s\n', ref_file);
    ds              = load(ref_file);

    %% load VIC# reconstruction
    vc7_file        = sprintf(vc7_pat, src_dir, s);
    fprintf('loading reconstruction %s\n', vc7_file);
    V               = loadvec3d(vc7_file);
    r1              = flip(1:size(V.X,1));
    r2              = 1:size(V.X,2);
    r3              = 1:size(V.X,3);
    ds.x1vec        = V.X(r1,1,1)';
    ds.x2vec        = V.Y(1,r2,1);
    ds.x3vec        = squeeze(V.Z(1,1,r3))';
    n_grid          = [length(ds.x1vec) length(ds.x2vec) length(ds.x3vec)];
    dx2             = mean(diff(ds.x2vec));
    dx3             = mean(diff(ds.x3vec));
    % get velocity field reconstruction
    ds.ui_recon     = cat(4, -V.U, V.V, V.W)*1e3;% m/s to mm/s
    ds.ui_recon     = ds.ui_recon(r1,r2,r3,:);% permute ordering to match
    ds.ui_uncertainty=nan(size(ds.ui_recon));
    ds.noiseVariance= nan(3,1);
    
    %% interpolate field for cross-validation
    ds.x_cross      = ds.xp_ref{1};
    ds.u_cross_ref  = ds.up_ref{1};
    ds.n_cross      = size(ds.x_cross,2);
    ds.u_cross_recon= zeros(3,ds.n_cross);
    ds.u_cross_uncertainty=nan(3,ds.n_cross);
    for c = 1 : 3
        ds.u_cross_recon(c,:) = interpn(ds.x1vec, ds.x2vec, ds.x3vec, ...
            ds.ui_recon(:,:,:,c), ds.x_cross(1,:), ds.x_cross(2,:), ds.x_cross(3,:), 'spline');
    end

    %% report cross-validatoin statistics
    u_cross_error   = ds.u_cross_recon - ds.u_cross_ref;
    u_cross_rms     = rms(u_cross_error,2);
    
    fprintf('   cross-validation error %5.1f %5.1f %5.1f mm/s (%d particles)\n', u_cross_rms, ds.n_cross);

    %% save
    dst_file        = sprintf(dst_pat, src_dir, s);
    fprintf('   saving reconstruction to %s\n', dst_file);
    save(dst_file, '-struct', 'ds');

    %% compare
    %continue;
    figure(1);
    clf;
    for c = 1 : 3
        plot(ds.u_cross_ref(c,:), ds.u_cross_recon(c,:), '.')
        hold on;
    end
        
end

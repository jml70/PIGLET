%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% import davis VIC# reconstructions back into MATALB format

% replace this with the path to your readimx installation
addpath([pwd '/../../../readimx-v2.1.9-win64/']);   

%% input parameters
% src_dir         = 'L:\shenfun\Re180\';
% src_pat         = '%s/downsample%dx/t%06d/s%04d-noise1.mat';
% vc7_pat         = '%s/downsample%dx/t%06d/noise1/s%04d/VIC+/B00001.vc7';
% dst_pat         = '%s/downsample%dx/t%06d/noise1/s%04d/B00001.mat';

src_dir         = 'L:\turtle\p512\';
src_pat         = '%s/downsample%dx/t%06d/s%04d-noise3.mat';
vc7_pat         = '%s/downsample%dx/t%06d/noise3/s%04d/VIC+/B00001.vc7';
dst_pat         = '%s/downsample%dx/t%06d/noise3/s%04d/B00001.mat';

t_range         = 16352;% 50000;
subdomain_range = 1:512;%1:72;
dsfactor        = 8;
vecskip         = [1 1 1];%[1 4 2];%

%% iterate
for it = t_range
    for s = subdomain_range
        %% load reference reconstruction
        ref_file        = sprintf(src_pat, src_dir, dsfactor, it, s);
        fprintf('loading reference %s\n', ref_file);
        ds              = load(ref_file);

        %% load VIC# reconstruction
        vc7_file        = sprintf(vc7_pat, src_dir, dsfactor, it, s);
        fprintf('loading reconstruction %s\n', vc7_file);
        V               = loadvec3d(vc7_file);
        % spatially downsample grid
        r1              = find(V.X(:,1,1) >= ds.x1ref(1) & V.X(:,1,1) <= ds.x1ref(end));
        r2              = find(V.Y(1,:,1) >= ds.x2ref(1) & V.Y(1,:,1) <= ds.x2ref(end))';
        r3              = find(V.Z(1,1,:) >= ds.x3ref(1) & V.Z(1,1,:) <= ds.x3ref(end));
        r1              = r1(1:vecskip(1):end);
        r2              = r2(1:vecskip(2):end);
        r3              = r3(1:vecskip(3):end);
        x1m             = V.X(r1,r2,r3);
        x2m             = V.Y(r1,r2,r3);
        x3m             = V.Z(r1,r2,r3);
        ds.x1vec        = x1m(:,1,1).';
        ds.x2vec        = squeeze(x2m(1,:,1));
        ds.x3vec        = squeeze(x3m(1,1,:)).';
        n_grid          = [length(ds.x1vec) length(ds.x2vec) length(ds.x3vec)];
        dx2             = mean(diff(ds.x2vec));
        dx3             = mean(diff(ds.x3vec));
        % get velocity field reconstruction
        ds.ui_recon     = cat(4, V.U, V.V, V.W)*1e3;
        ds.ui_recon     = ds.ui_recon(r1,r2,r3,:);
        
        %% save
        dst_file        = sprintf(dst_pat, src_dir, dsfactor, it, s);
        fprintf('   saving reconstruction to %s\n', dst_file);
        save(dst_file, '-struct', 'ds');
    end
end

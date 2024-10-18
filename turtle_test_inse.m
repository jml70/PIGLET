addpath([pwd '/../misc/']);
makepath;

%% input parameters
src_dir             = 'L:\turtle\p512';
simname             = 'p512';
recon_pat           = '%s/downsample%dx/t%06d/noise0/s%04d-t0-8.mat';
subdomain_range     = 1:512;

downsample          = 32;
tstep               = 8160;

font_size           = 28;
fig_offset          = 10;

%% iterate over reconstruction
n_sample            = length(subdomain_range);

dwdt_res_mean       = 0;
dwdt_res_meansq     = 0;
dwdt_lhs_mean       = 0;
dwdt_lhs_meansq     = 0;
dwdt_rhs_mean       = 0;
dwdt_rhs_meansq     = 0;

for s = 1 : n_sample
    %% load
    sampleid            = subdomain_range(s);
    src_file            = sprintf(recon_pat, src_dir, downsample, tstep, sampleid);
    fprintf('loading reconstruction from %s\n', src_file);
    fs                  = load(src_file);
    x1ref               = fs.x1ref;
    x2ref               = fs.x2ref;
    x3ref               = fs.x3ref;
    xp                  = fs.xp{1};
    up                  = fs.up{1};
    flow                = fs.flow;
    domain_lim          = fs.domain_lim;
    
    flow.u_prime        = sqrt(2/3*flow.moments.tke(end));
    flow.tau_eta        = flow.moments.enstrophy(end).^-0.5;
    flow.eta            = sqrt(flow.parameters.nu*flow.tau_eta);
    x1vec               = fs.x1vec;
    x2vec               = fs.x2vec;
    x3vec               = fs.x3vec;
    n_t                 = length(fs.t);

    %% evaluate vorticity derivative in time
    [dwdt_res, dwdt_lhs, dwdt_rhs] = ...
        INSEres(fs.ui_recon_t, fs.x1vec, fs.x2vec, fs.x3vec, fs.t, fs.flow.parameters.nu);

    %% report
    R = corrcoef(dwdt_lhs{1}(:), dwdt_rhs{1}(:));
    fprintf('correlation coefficient: %g\n', R(1,2));
    
    %% add to sum
    for it = 1 : n_t
        dwdt_res_mean  = dwdt_res_mean  + dwdt_res{it}   / n_sample / n_t;
        dwdt_res_meansq= dwdt_res_meansq+ dwdt_res{it}.^2/ n_sample / n_t;
        dwdt_rhs_mean  = dwdt_rhs_mean  + dwdt_rhs{it}   / n_sample / n_t;
        dwdt_rhs_meansq= dwdt_rhs_meansq+ dwdt_rhs{it}.^2/ n_sample / n_t;
        dwdt_lhs_mean  = dwdt_lhs_mean  + dwdt_lhs{it}   / n_sample / n_t;
        dwdt_lhs_meansq= dwdt_lhs_meansq+ dwdt_lhs{it}.^2/ n_sample / n_t;
    end
end

%% finish averaging
dwdt_res_std = sqrt(dwdt_res_meansq - dwdt_res_mean.^2);
dwdt_rhs_std = sqrt(dwdt_rhs_meansq - dwdt_rhs_mean.^2);
dwdt_lhs_std = sqrt(dwdt_lhs_meansq - dwdt_lhs_mean.^2);

%% evaluate normalised residual on tracer positions
for s = 1 : n_sample
    %% load
    sampleid            = subdomain_range(s);
    src_file            = sprintf(recon_pat, src_dir, downsample, tstep, sampleid);
    fprintf('loading reconstruction from %s\n', src_file);
    fs                  = load(src_file);
    
    %% evaluate vorticity derivative in time
    [dwdt_res, dwdt_lhs, dwdt_rhs] = ...
        INSEres(fs.ui_recon_t, fs.x1vec, fs.x2vec, fs.x3vec, fs.t, fs.flow.parameters.nu);
    dwdt_res_norm = dwdt_res;
    for it = 1 : n_t
        % normalise residual
        dwdt_res_norm{it} = (dwdt_res{it} - dwdt_res_mean) ./ dwdt_res_std;
    end
    
    %% interpolate residual field
    for it = 1 : n_t
        R_rhs_lhs   = corrcoef(dwdt_rhs{it}(:), dwdt_lhs{it}(:));
        fprintf('R^2(dw/dt, curl(u x w)) = %g\n', R_rhs_lhs(1,2));
        dwdt_interp = zeros(size(fs.xp{it}));
        for c = 1 : 3
            dwdt_interp(c,:)=interpn(fs.x1vec, fs.x2vec, fs.x3vec, dwdt_res_norm{it}(:,:,:,c), ...
                fs.xp{it}(1,:), fs.xp{it}(2,:), fs.xp{it}(3,:), 'spline', 0);
        end
        fs.ap{it} = dwdt_interp;
    end

    %% save
    fprintf('saving to %s\n', src_file);
    save(src_file,'-struct','fs');
end

%% compare
figure(1);
clf;
plot(dwdt_lhs(:), dwdt_rhs(:), '.');
%axis equal tight square;
p = polyfit(dwdt_lhs(:), dwdt_rhs(:), 1);
dwdt_range = [min(dwdt_lhs(:)) max(dwdt_rhs(:))];
hold on;
fprintf('slope=%g\n',p(1))
plot(dwdt_range, polyval(p,dwdt_range), 'k-','linewidth',2);
plot(dwdt_range, dwdt_range, 'k--','linewidth',2);

%% view slice
figure(3);
hslice = slicen(x1vec, x2vec, x3vec, sqrt(sum(dwdt_res_norm{it}.^2,4)), x1vec(1:16:64), [], x3vec(1:16:64));
axis equal tight
view(3);
colormap jet;
colorbar;
set(hslice,'edgecolor','none','facecolor','interp');
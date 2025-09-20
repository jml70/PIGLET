%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% perform POD on velocity field data from square prism experiment
addpath([pwd '/../misc'])
%% input parameters
src_dir             = 'L:\ptvdata\SquarePrism\';
% src_pat             = '%s/%s/t%05d/VIC+/B00001.mat';
% dset                = 'ds10/';
src_pat             = '%s/%s/t%05d.mat';
dst_pat             = '%s/%s/t%05d-pod12.mat';
dset                = 'ds10/480/epoch5/';

%src_pat             = '%s/%s/t%05d.mat';
src_range           = 1:480;
font_size           = 20;
n_modes             = 12;

b_save              = true; % flag whether to save decomposition back to file

%% create flow object
flow.U0             = 150; % freestream velocity, mm/s
flow.nu             = 1; % kinematic viscosity, mm^2/s
flow.H              = 50; % prism height, mm

%% load vector fields
n_samples           = length(src_range);
velocity            = cell(1,n_samples);
for sidx = 1 : n_samples
    src_file            = sprintf(src_pat, src_dir, dset, src_range(sidx));
    fprintf('loading %s\n', src_file);
    ds                  = load(src_file);
    
    ui_recon            = ds.ui_recon;
    velocity{sidx}      = ui_recon(:);
end
velocity            = cell2mat(velocity);

%% define grid
x1vec               = ds.x1vec;
x2vec               = ds.x2vec;
x3vec               = ds.x3vec;
n_grid              = [length(x1vec) length(x2vec) length(x3vec)];
[x1m,x2m,x3m]       = ndgrid(x1vec,x2vec,x3vec);

%% compute Reynolds decomposition
mean_velocity       = mean(velocity, 2);
fluctuation         = velocity - mean_velocity;
mean_fluctuation    = mean(fluctuation.^2, 2);

%% compute singular value decomposition
fprintf('computing singular value decomposition...\n');
sigma2              = svd(fluctuation);

% project onto truncated SVD 
[modes, sigma2_first]= svds(fluctuation, n_modes);
coefs               = modes' * fluctuation;
projection          = modes * coefs; % projection onto lowest order modes
residual            = fluctuation - projection;
mean_residual       = mean(residual.^2, 2);

%% save decomposition back to file
if b_save
    %% 
    %% iterate over files
    for sidx = 1 : n_samples
        %% load file
        src_file            = sprintf(src_pat, src_dir, dset, src_range(sidx));
        fprintf('decomposing %s...\n', src_file);
        ds                  = load(src_file);
        ui_recon            = ds.ui_recon;
    
        %% compute decomposition
        % evaluate velocity fluctuation
        vel_prime           = ds.ui_recon(:) - mean_velocity;
        % project onto mean and lowest order modes
        vel_proj            = modes * (modes' * vel_prime) + mean_velocity;
        % reshape
        ds.ui_mean          = reshape(vel_proj, size(ds.ui_recon));
        ds.n_pod_modes      = n_modes;

        %% interpolate on velocity inputs
        x_train             = ds.xp{1};
        x_cross             = ds.xp_ref{1};
        n_train             = size(x_train,2);
        n_cross             = size(x_cross,2);
        U_train             = zeros(3, n_train);
        U_cross             = zeros(3, n_cross);
        for i = 1 : 3
            U_train(i,:)     = interpn(ds.x1vec, ds.x2vec, ds.x3vec, ...
                ds.ui_mean(:,:,:,i), x_train(1,:), x_train(2,:), x_train(3,:), 'spline');
            U_cross(i,:)     = interpn(ds.x1vec, ds.x2vec, ds.x3vec, ...
                ds.ui_mean(:,:,:,i), x_cross(1,:), x_cross(2,:), x_cross(3,:), 'spline');
        end
        % apply decomposition to particle input data
        ds.up_ref_mean      = {U_cross};
        ds.up_mean          = {U_train};
        ds.up               = {ds.up{1} - U_train};

        %% save to file
        dst_file            = sprintf(dst_pat, src_dir, dset, src_range(sidx));
        fprintf('     saving %s\n', dst_file);
        % if exist(dst_file, 'file')
        %     warning('file exists, will not overwrite');
        %     continue;
        % end
        save(dst_file, '-struct', 'ds');
    end

end

%% reshape 
field_size          = size(ui_recon);
modes               = reshape(modes, [field_size n_modes]);
mean_velocity       = reshape(mean_velocity, field_size);
mean_fluctuation    = reshape(mean_fluctuation, field_size);
mean_residual       = reshape(mean_residual, field_size);

%% plot mode variance
figure(1);
clf;
modeindex           = 1 : n_samples;
total_energy        = sum(sigma2);
energy_frac         = cumsum(sigma2) / total_energy;
plot(modeindex, energy_frac, '.');
xlabel('Mode')
ylabel('Cumulative Energy')
pbaspect([4/3 1 1]);

%% plot mean square fluctuation
figure(2);
clf;
tiledlayout(2,3);
ix3     = round(length(x3vec)/2);
max_level= [5000 3000 3000]/150^2;

% Reynolds stresses
for i = 1 : 3
    nexttile;
    contourf(x2vec, x1vec, mean_fluctuation(:,:,ix3,i)/flow.U0^2);
    axis equal tight xy;
    tstr=sprintf('Reynolds Stress $\\langle u_%d'' u_%d''\\rangle$', i, i);
    title(tstr,'interpreter','latex','fontsize',font_size);
    xlabel('$x$ [mm]','interpreter','latex','fontsize',font_size);
    ylabel('$y$ [mm]','interpreter','latex','fontsize',font_size);
    cb=colorbar;
    clim([0 1].*clim)
end

% residual stresses
for i = 1 : 3
    nexttile;
    contourf(x2vec, x1vec, mean_residual(:,:,ix3,i)/flow.U0^2);
    axis equal tight xy;
    tstr=sprintf('Residual Stress $\\langle u_%d'' u_%d''\\rangle$', i, i);
    title(tstr,'interpreter','latex','fontsize',font_size);
    xlabel('$x$ [mm]','interpreter','latex','fontsize',font_size);
    ylabel('$y$ [mm]','interpreter','latex','fontsize',font_size);
    cb=colorbar;
    clim([0 1].*clim)
end

%% plot POD modes
figure(3);
clf;
for m = 1 : n_modes
    nexttile;
    c       = 2;
    scale   = 1000;
    ix3     = round(length(x3vec)/2);
    u_mode  = modes(:,:,:,:,m);
    bg      = u_mode(:,:,ix3,c)/ flow.U0;
    
    % background
    h       = pcolor(x2vec, x1vec, bg);
    set(h,'edgecolor', 'none', 'FaceColor', 'interp');
    hold on;
    % reconstructed vectors
    quiversc(x2m(:,:,ix3), x1m(:,:,ix3), u_mode(:,:,ix3,2), u_mode(:,:,ix3,1), scale, 'k');

    titstr=sprintf('mode %d, %0.1f%% total energy', m, sigma2(m)/total_energy*100);
    title(titstr);
    colormap redblue;
    axis equal tight;
    
    drawnow;
end

%% find cross-correlation
return;
figure(2);
clf;

for x0 = -150 : 50 : 100
    nexttile;
    xcorrel             = [50 x0 0]; % point to compute cross correlation with
    
    % find nearest point for cross-correlation
    ix1p                = knnsearch(x1vec(:), xcorrel(1));
    ix2p                = knnsearch(x2vec(:), xcorrel(2));
    ix3p                = knnsearch(x3vec(:), xcorrel(3));
    % evaluate cross-correlation
    fluctuation         = reshape(fluctuation, [field_size n_samples]);
    Rij_x0              = zeros([n_grid 3 3]);
    for j = 1 : 3
        asdf =  mean(fluctuation .* fluctuation(ix1p,ix2p,ix3p,j,:), 5);
        Rij_x0(:,:,:,:,j) = asdf;
    end
    
    % plot cross-correlation
    i       = 2;
    j       = 2;
    bg      = Rij_x0(:,:,ix3p, i, j);
    h       = pcolor(x2vec-x0, x1vec, bg);
    hold on;
    plot(x2vec(ix2p)-x0, x1vec(ix1p), 'ko', 'markerfacecolor', 'k')
    
    set(h,'edgecolor', 'none', 'FaceColor', 'interp');
    axis equal tight xy;
    colormap(flip(brewermap(64,'RdBu')))
    cb=colorbar;
    caxis([-1 1]*1e3)
    xlim([-150 150])
end
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
% test the generation of synthetic velocity fields using random
% realisations of turbulent channel flow
makepath;

%% input parameters
src_dir         = 'L:\shenfun\Re180\';
correl_pat      = '%s/%s/epoch%d/GPModel.mat';
epoch           = 5;                % training epoch
dset            = 'downsample2x/noise1/360u';
font_size       = 20;
trecon          = 50e3;%50e3:2500:60e3;   % timesteps to perform reconstructions for; if not set or empty, is loaded from model
subdomain_range = 1;%:72;             % range of datasets to process
b_cache_correlation= true;         % if available, use previously loaded correlation object

n_trials        = 10;

%% start parallel pool
pool            = gcp('nocreate');
if isempty(pool)
    pool        = parpool('Threads');
end

%% load correlation from file
correl_file     = sprintf(correl_pat, src_dir, dset, epoch);
fprintf('loading twopoint correlation from %s\n', correl_file);
if exist('correlation', 'var') ~= 0 && b_cache_correlation
    warning('using previously loaded correlation object');
else
    fs              = load(correl_file);
    correlation     = fs.correlation;
    flow            = fs.flow;
    if exist('trecon','var') == 0 || isempty(trecon)
        trecon      = fs.tstep;
    end
    clear fs;
end

%% details of domain
n_spline            = correlation.n_basis;
n_k2                = correlation.n_k2;
n_k3                = correlation.n_k3;
domain_lim          = correlation.domain_lim;
domain              = correlation.domain;

x1vec               = correlation.x1vec;
x2vec               = correlation.r2vec;
x3vec               = correlation.r3vec;
[x1m,x2m,x3m]       = ndgrid(x1vec,x2vec,x3vec);
pos                 = [x1m(:) x2m(:) x3m(:)]';
n_x1                = length(x1vec);
n_grid              = size(x1m);
correlation.updateKernelStandardDeviation('ForceUpdate',false);

%% find reference reynolds stress
uiuj_ref            = correlation.reynoldsStress([1;0;0]*x1vec);

%% generate some random realisations
fprintf('generating random realisations...\n');
uiuj_mean           = zeros(n_x1, 3, 3);
tic;
for n = 1 : n_trials
    %% generate random weights with unit Gaussian distribution
    n_weights           = 3*n_spline*n_k2*n_k3;
    normweights         = randn(n_weights, 1);
    weights             = correlation.unNormaliseWeights(normweights);
    %% evaluate velocity on regular grid
    vel                 = correlation.evaluateWeightsAt(weights, pos); % 3 x P
    vel                 = reshape(vel, [3 size(x1m)]);
    vel                 = permute(vel, [2 3 4 1]);
    %% add to mean
    for i = 1 : 3
        for j = 1 : 3
            uiuj_mean(:,i,j) = uiuj_mean(:,i,j) + mean(vel(:,:,:,i).*vel(:,:,:,j), [2 3])            / n_trials;
        end
    end
    fprintf('   %d/%d %0.3f s\n', n, n_trials, toc);
end

%% compare reynolds stress from synthetic samples
figure(1);
clf;
cmap = brewermap(6,'Dark2');
cidx = 1;

for i = 1 : 3
    for j = i : 3
        legstr=sprintf('$\\langle u_%du_%d \\rangle$ Ref.', i, j);
        plot(x1vec, uiuj_ref(:,i,j), '.-', 'Color', cmap(cidx,:), 'DisplayName', legstr);
        hold on;
        legstr=sprintf('$\\langle u_%du_%d \\rangle$ Syn.', i, j);
        plot(x1vec, uiuj_mean(:,i,j), 'o-', 'Color', cmap(cidx,:), 'DisplayName', legstr);
        cidx= cidx+1;
    end
end
pbaspect([4/3 1 1]);
xlabel('$x/h$','Interpreter','latex','FontSize',font_size);
set(legend,'interpreter','latex','fontsize',font_size)

%% display slice in 2D
figure(2);
clf;
c = 2;
ix3=find(x3vec==0);
scale=.05;
bg = vel(:,:,ix3,c);

% background
h = pcolor(x2vec, x1vec, bg);
set(h,'edgecolor', 'none', 'FaceColor', 'interp');
hold on;
% reference vectors
quiversc(x2m(:,:,ix3), x1m(:,:,ix3), vel(:,:,ix3,2), vel(:,:,ix3,1), scale, 'k-');

axis equal tight xy;
cb=colorbar;
colormap(redblue);
caxis([-1 1]*0.2);
xlim(x2vec([1 end]));
ylim(x1vec([1 end]));
title(cb,'$u/U_b$', 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);

ylabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
xlabel('$x/h$', 'interpreter', 'latex', 'fontsize', font_size);
title('Velocity', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);

%% 
V               = struct('winCtrsX', x1vec, 'winCtrsY', x2vec, 'winCtrsZ', x3vec, ...
    'ux', vel(:,:,:,1), 'uy', vel(:,:,:,2), 'uz', vel(:,:,:,3));
V               = gradient_fun(V, @gradient_o2, {'QA', 'QW'});

%% display reconstruction in 3D
figure(3);
clf;
%layout=tiledlayout(1,2);
nexttile;
c           = 1;
showslice   = true; % show slice
showslicevec= true;
showsurf    = true; % show isosurfaces
r1slice     = [];%knnsearch(x1vec(:), -0.5);
r2slice     = 3:8:n_grid(2);
r3slice     = [n_grid(3)];

Vplot       = V;
u_hat       = Vplot.ux / flow.u_tau;
omega_hat   = squeeze(Vplot.omega(c,:,:,:)) * flow.tau_nu;
enst_hat    = Vplot.QA*4 * flow.tau_nu^2;
c_lim       = [-1 1]*1.5;%[0 1.2];
cmap        = brewermap(64,'RdBu');1-inferno;%

colormap(gca, cmap);
clim(c_lim);
hold on;

% slice of velocity field
if showslice
    h_slice = slicen(x1vec, x2vec, x3vec, u_hat, x1vec(r1slice), x2vec(r2slice), x3vec(r3slice));
    set(h_slice, 'EdgeColor', 'none', 'FaceColor', 'interp');
end

% vectors on velocity field slices
if showslicevec
    % slices in x-z plane
    r1=1:1:n_grid(1);
    r2=r2slice;
    r3=1:1:n_grid(3);
    scale=.25;
    hquiv_xz = quiver3(x1m(r1,r2,r3),x2m(r1,r2,r3),x3m(r1,r2,r3),...
        scale*Vplot.ux(r1,r2,r3), 0*Vplot.uy(r1,r2,r3), scale*Vplot.uz(r1,r2,r3), ...
        0, 'k');
    % slices in x-y plane
    scale=.05;
    r1=1:1:n_grid(1);
    r2=1:1:n_grid(2);
    r3=r3slice;
    hquiv_xy = quiver3(x1m(r1,r2,r3),x2m(r1,r2,r3),x3m(r1,r2,r3),...
        scale*Vplot.ux(r1,r2,r3), scale*Vplot.uy(r1,r2,r3), 0*Vplot.uz(r1,r2,r3), ...
        0, 'k');
    %
    set([hquiv_xy, hquiv_xz],'LineWidth',1);
end

if showsurf
    enst_max  = max(enst_hat, [], 'all');  
    enst_levels= [.05];%[.2 .5]* enst_max;
    h_surf  = [];
    for n = 1 : length(enst_levels)
        fv      = isosurfacend(x1m, x2m, x3m, enst_hat, enst_levels(n));
        fv_caps = isocapsnd(x1m, x2m, x3m, enst_hat, enst_levels(n));
        n_verts = size(fv.vertices,1);
        nc      = isocolorsnd(x1m, x2m, x3m, u_hat, fv.vertices);
        h_surf(n) = patch(fv, 'FaceColor', 'interp', ...
            'EdgeColor', 'none', ...
            'FaceVertexCData', nc);
        patch(fv_caps, 'EdgeColor', 'none', 'FaceColor', [.2 .2 .2]);
    end
end

% wall boundary patch
patch(domain_lim(1,[1 1 1 1]), domain_lim([1 1 2 2],2), domain_lim([1 2 2 1],3), [1 1 1]*.5)
%patch(domain_lim(1,[1 1 2 2]), domain_lim([1 2 2 1],2), domain_lim([2 2 2 2],3), [1 1 1]*.5)


axis equal xy;
axis(domain_lim(:))
clim(c_lim);

view(40,-60);
%view(90,-90);
camup([1 0 0]);
box on;
xlabel('$x_2/h$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$x_1/h$', 'interpreter', 'latex', 'fontsize', font_size);
zlabel('$x_3/h$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'TickLabelInterpreter','latex','fontsize',font_size);


%cmap        = redblue;% brewermap(64, 'PRGn');

cb=colorbar;
title(cb,'$v^+$', 'interpreter', 'latex', 'fontsize', font_size);
set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
set(gcf,'color','w');

camlight headlight;
%camlight(30,-60)
lighting gouraud;

exportgraphics(gcf, 'ukfluids/tcf_particles.png', 'Resolution', 300);
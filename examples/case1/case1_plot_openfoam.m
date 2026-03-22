%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% case1_plot_openfoam.m
%
% Plot OpenFOAM simulation output for duct flow
addpath([pwd '/../../foam']);
addpath([pwd '/../../../misc']);

%% input parameters
mean_file   = 'L:\DAChallenge\plotyz_Retau1000.dat.txt';
src_dir     = 'L:/DAChallenge/duct1000/';
src_pat_U   = '%s/%d/U';    % pattern for velocity field files, where %s is src_dir and %d is time step
src_tstep   = 1998;         % time step to plot
n_grid      = [100 64 64];  % size of mesh

%% read mesh
fprintf('loading mesh from %s\n', src_dir);
mesh        = cfdReadOpenFoamMesh(src_dir);
fprintf('mesh has %d elements', mesh.numberOfElements);
Xg          = case1ToStructuredGrid([mesh.elements.centroid], n_grid);
x1vec       = Xg(:,1,1,1);
x2vec       = Xg(1,:,1,2)';
x3vec       = squeeze(Xg(1,1,:,3));

%% load LES velocity field
src_U       = sprintf(src_pat_U, src_dir, src_tstep);
fprintf('load field from %s\n', src_U);
U           = cfdReadU(src_U); % read velocity field from OpenFOAM output
U           = case1ToStructuredGrid(U, n_grid);
Umean       = squeeze(mean(U,1));

%% load reference velocity field
[Vdns,flow] = case1_loadmean(mean_file);

%% plot
figure(1);
clf;
ix=1;
scale=0.5;
pcolor(squeeze(Xg(ix,:,:,2)), ...
       squeeze(Xg(ix,:,:,3)), ...
       squeeze( U(ix,:,:,1)), ...
       'EdgeColor', 'none', ...
       'FaceColor', 'interp');
hold on;
quiversc(squeeze(Xg(ix,:,:,2)), ...
       squeeze(Xg(ix,:,:,3)), ...
       squeeze( U(ix,:,:,2)), ...
       squeeze( U(ix,:,:,3)), ...
       scale, 'k');
axis equal tight xy;
colorbar;
xlim([0 2]);
ylim([0 2]);

%% plot
figure(2);
clf;
plot(Vdns.y/flow.h, Vdns.U(:,257,1)/flow.U_bulk, 'k-', 'DisplayName', 'DNS $z=0$');
hold on;
plot(Vdns.z/flow.h, Vdns.U(257,:,1)/flow.U_bulk, 'k--', 'DisplayName', 'DNS $y=0$');
plot(x2vec, Umean(:,32,1), 'ko', 'DisplayName', 'LES $z=0$');
plot(x3vec, Umean(32,:,1), 'kx', 'DisplayName', 'LES $y=0$');
xlabel('$y/h$','interpreter','latex');
ylabel('$U/U_{\infty}$','interpreter','latex');
pbaspect([4/3 1 1]);
set(gca,'ticklabelinterpreter','latex','fontsize',20);
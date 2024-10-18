%% input parameters
% path to data
if isunix
    sim_dir         = '/scratch/jml1g18/turtle/p512/';
else
    sim_dir         = 'L:\turtle\p512';
end
% figure creation options
fig_dir             = [sim_dir '/32x32_eul_12345/'];
stat_file           = fullfile(fig_dir,'reconstruction_statistics_i006400.mat');
font_size           = 24;

%% load data
load(stat_file);
box_size            = 2*pi/n_box_per_side;
n_particles_per_box = n_particles/N^3 * N_recon^3;
rho_p               = n_particles_per_box / box_size^3;
dx_bar              = rho_p^(-1/3);
kappa_nyquist       = pi/dx_bar;

%% report correlation coefficient between reconstruction and ground truth
Rij_kriging_mean    = uiuj_recon_ref_mean ./ sqrt(uiuj_ref_mean .* uiuj_recon_mean);
R_overall           = trace(uiuj_recon_ref_mean)./(sqrt(trace(uiuj_ref_mean) * trace(uiuj_recon_mean)));

fprintf('domain size:    %d\n', N);
fprintf('box size:       %dx%dx%d\n', size(x1i));
fprintf('#particles:     %d\n', n_particles);
fprintf('#particles/box: %0.1f\n', n_particles_per_box);
fprintf('#box:           %d\n', n_box_range);
fprintf('\n');
fprintf('ui error:       %f %f %f\n', ui_rms_error);
fprintf('ui var:         %f %f %f\n', diag(uiuj_ref_mean));
fprintf('ui recon var:   %f %f %f\n', diag(uiuj_recon_mean));
fprintf('ui correlation: %f %f %f\n', diag(Rij_kriging_mean));
fprintf('overall correlation coefficient:  %f\n', R_overall);

%% plot local solution in 2D
figure(2);
clf;
c=3;
iz=N_recon/2;
layout = tiledlayout(1,2,'padding','compact','tilespacing','compact');

nexttile;
imagesc(xi, xi, ui_kriging(:,:,iz,c)');
hold on;
quiver(x1i(:,:,iz), x2i(:,:,iz), ui_kriging(:,:,iz,1), ui_kriging(:,:,iz,2), 'g');
quiver(x1i(:,:,iz), x2i(:,:,iz), ui_ref(:,:,iz,1), ui_ref(:,:,iz,2), 'k');
axis equal tight xy;
xlim(xi([1 end])+dx/2*[-1 1]);
ylim(xi([1 end])+dx/2*[-1 1]);
caxis([-1 1]*3);
title('Reconstruction')

nexttile;
imagesc(xi, xi, ui_ref(:,:,iz,c)');
hold on;
quiver(x1i(:,:,iz), x2i(:,:,iz), ui_ref(:,:,iz,1), ui_ref(:,:,iz,2), 'k');
axis equal tight xy;
xlim(xi([1 end])+dx/2*[-1 1]);
ylim(xi([1 end])+dx/2*[-1 1]);
caxis([-1 1]*3);
colormap redblue;
title('Reference')

drawnow;
saveas(gcf, fullfile(fig_dir, 'reconstruction_2D_local.fig'));

%% plot PSD of reconstruction and reference
figure(11);
clf;
pos=k_PSD>0;
PSD_norm=mean(PSD_ref(pos,:),2);
semilogx(k_PSD(pos), mean(PSD_ref(pos,:),2)./PSD_norm, 'o-', 'DisplayName', 'Reference PSD');
hold on;
plot(k_PSD(pos), mean(PSD_recon(pos,:),2)./PSD_norm, 'x-', 'DisplayName', 'Reconstruction PSD');
plot(k_PSD(pos), abs(mean(PSD_recon_ref(pos,:),2))./PSD_norm, 's-', 'DisplayName', 'Cospectrum');

plot(kappa_nyquist*[1 1], [0 1], 'k--', 'DisplayName', '$\pi \rho_p^{-1/3}$');

xlabel('Wavenumber $\kappa$', 'interpreter','latex','fontsize',font_size);
ylabel('PSD','interpreter','latex','fontsize',font_size);
pbaspect([4/3 1 1]);
set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
set(legend,'interpreter','latex','location','southwest');
ylim([0 1]);

titstr=sprintf('R = %0.4f, %s', R_overall, stat_file);
title(titstr,'interpreter','tex','fontsize',font_size);

drawnow;
saveas(gcf, fullfile(fig_dir, 'PSD.fig'));

%% plot error
figure(13);
clf;
iz=8;
layout=tiledlayout(1,3,'Padding','Compact','TileSpacing','Compact');
font_size=16;
for c=1:3
    nexttile;
    imagesc(xi, xi, sqrt(ui_ms_error(:,:,iz,c)')/uprime);
    axis equal tight xy;
    cb=colorbar;
    title(sprintf('$\\Delta u_%d$',c), 'interpreter','latex','fontsize',font_size);
    title(cb,sprintf('$\\langle \\Delta u_%d^2\\rangle^{1/2}/u''$',c), 'interpreter','latex','fontsize',font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    caxis([0 0.5]);
end
drawnow;
saveas(gcf, fullfile(fig_dir, 'spatial_error_distribution.fig'));

return;
%% plot local solution in 3D
figure(3);
clf;
scale=.01;

% particle data
plot3(xp(1,:),xp(2,:),xp(3,:),'k.');
hold on;
hpart = quiver3sc(xp(1,:)',xp(2,:)',xp(3,:)', ...
    squeeze(up(1,k0,:)), ...
    squeeze(up(2,k0,:)), ...
    squeeze(up(3,k0,:)),scale,'k');
%set(hpart,'linewidth', 2);

tke         = 0.5 * sum(ui_kriging.^2,4);
tke_mean    = uprime^2*3/2;
c           = 1;
uhat        = ui_kriging(:,:,:,c) / uprime;
hpatch = slicen(x1i, x2i, x3i, uhat, xi(32), xi(32), xi(32));
set(hpatch, 'edgecolor', 'none', 'facealpha', 1);
colormap(redblue);
caxis([-3 3])
%set(hpatch,'facecolor','flat');
%{
% reconstructed velocity data
quiver3sc(x1i, x2i, x3i, ui_kriging(:,:,:,1), ui_kriging(:,:,:,2), ui_kriging(:,:,:,3), scale, 'r');

% reference velocity data
quiver3sc(x1i, x2i, x3i, ui_ref(:,:,:,1), ui_ref(:,:,:,2), ui_ref(:,:,:,3), scale, 'k');
%}

axis equal tight xy;
axis(xi([1 end 1 end 1 end]) + [-1 1 -1 1 -1 1]*dx);
view(3);
xlabel('$x$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$y$', 'interpreter', 'latex', 'fontsize', font_size);
zlabel('$z$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
drawnow;
saveas(gcf, fullfile(fig_dir, 'reconstruction_3D_local.fig'));

%% plot full reconstruction in 2D
figure(20);
clf;
c=3;
iz=9;
scale=0.1;
layout = tiledlayout(1,2,'padding','compact','tilespacing','compact');

[x1m,x2m] = ndgrid(x,x);
rx = 1 : 4 : N;
ry = 1 : 4 : N;

% draw reconstruction
ax=nexttile;
imagesc(x, x, (ui_recon(:,:,iz,3)-ui_full(:,:,iz,3))' / uprime);
%imagesc(x, x, ui_recon(:,:,iz,3)' / uprime);
hold on;
quiversc(x1m(rx,ry), x2m(rx,ry), ui_recon(rx,ry,iz,1), ui_recon(rx,ry,iz,2), scale, 'r');
quiversc(x1m(rx,ry), x2m(rx,ry),  ui_full(rx,ry,iz,1),  ui_full(rx,ry,iz,2), scale, 'k');
axis equal tight xy;
xlim([0 2*pi]);
ylim([0 2*pi]);
caxis([-1 1]);
title('Reconstruction', 'interpreter', 'latex', 'fontsize', font_size);

cb=colorbar;
title(cb, 'Error $\Delta u_3/u''$', 'interpreter', 'latex', 'fontsize', font_size);

ax(2)=nexttile;
imagesc(x, x, ui_full(:,:,iz,3)'/uprime);
hold on;
quiversc(x1m(rx,ry), x2m(rx,ry),  ui_full(rx,ry,iz,1),  ui_full(rx,ry,iz,2), scale, 'k');
axis equal tight xy;
xlim([0 2*pi]);
ylim([0 2*pi]);
caxis([-1 1]*3);
title('Ground Truth', 'interpreter', 'latex', 'fontsize', font_size);

cb=colorbar;
title(cb, '$u_3/u''$', 'interpreter', 'latex', 'fontsize', font_size);

set(ax,'ticklabelinterpreter','latex','fontsize',font_size);
linkaxes(ax,'xy');

colormap redblue;

drawnow;
saveas(gcf, fullfile(fig_dir, 'reconstruction_2D_full.fig'));
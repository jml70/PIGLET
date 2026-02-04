addpath(genpath([fileparts(mfilename('fullpath')) '/core']));
addpath([pwd '/../misc']);
%% input parameters
src_dir                 = 'L:\turtle\p512\';
%recon_stat_pat          = '%s/downsample%dx/t008160/noise0/kriging_statistics_t0-32.mat';
%recon_stat_pat          = '%s/downsample%dx/t016352/noise0/kriging_statistics_r3.mat';
%recon_stat_pat          = '%s/downsample%dx/t016352/noise3/vicplus_statistics.mat';
%recon_stat_pat          = '%s/downsample%dx/t016352/noise3/kriging_statistics.mat';
%recon_stat_pat          = '%s/downsample%dx/t016352/noise3/BlobGP/kriging_statistics.mat';
recon_stat_pat          = '%s/downsample%dx/t016352/noise1_212/trunc128_30_statistics.mat';
n_downsample            = 8;
fig_offset              = 100;

font_size               = 20;

b_plot_reconstruction_3D= false;
b_plot_reconstruction_2D= true;
b_plot_mean_velocity    = false;
b_plot_PSD              = false;
b_plot_reynolds_stress  = false;
b_plot_error_variance   = true;
b_plot_snr              = false;
b_plot_correlation      = false;
b_plot_z_score          = true;

addpath([pwd '/../shenfun/'])

%% load data
stat_file               = sprintf(recon_stat_pat, src_dir, n_downsample);
fprintf('loading statistics from %s\n', stat_file);
load(stat_file);
flow.tau_eta=1/sqrt(flow.moments.enstrophy(end));
flow.u_prime=sqrt(2/3*flow.moments.tke(end));
flow.nu=flow.parameters.nu;
flow.eta=sqrt(flow.tau_eta*flow.parameters.nu);
n_p_mean=mean(n_p_recon);
box_size=2*pi/8;
%% report
fprintf('statistics of %d fields\n', n_subdomain);
fprintf('n_p=%0.0f, MSE = %g %g %g\n', n_p_mean, ui_mse_vav)
fprintf('%f\t', [n_p_mean, ui_mse_vav]);
fprintf('\n');

%% evaluate velocity gradients
V               = struct('winCtrsX', x1vec, 'winCtrsY', x2vec, 'winCtrsZ', x3vec, ...
    'ux', ui_recon(:,:,:,1), 'uy', ui_recon(:,:,:,2), 'uz', ui_recon(:,:,:,3));
Vref            = struct('winCtrsX', x1vec, 'winCtrsY', x2vec, 'winCtrsZ', x3vec, ...
    'ux', ui_ref(:,:,:,1), 'uy', ui_ref(:,:,:,2), 'uz', ui_ref(:,:,:,3));

V               = gradient_fun(V, @gradient3, {'QA', 'QW'});
Vref            = gradient_fun(Vref, @gradient3, {'QA', 'QW'});

%% display reconstruction in 3D
if b_plot_reconstruction_3D
    %% display reconstruction in 3D
    figure(fig_offset+1);
    clf;
    
    rng         = 1:size(xp,2);%min(1000,n_p_recon);
    c           = 1;
    showvec     = true; % show vector field
    showpart    = false; % show particle cloud 
    showpartvec = false;% show particle vectors
    showsurf    = true; % show isosurfaces
    showvol     = false;% show volume visualisation
    showslice   = true;
    r1slice     = n_grid(1);
    r2slice     = 1;n_grid(2);
    r3slice     = 1;%n_grid(3);
    vecskip     = 2;
    scale       = 4;
    
    xp_hat      = xp/flow.eta;
    x1m_hat     = x1m/flow.eta;
    x2m_hat     = x2m/flow.eta;
    x3m_hat     = x3m/flow.eta;
    x1hat       = x1vec/flow.eta;
    x2hat       = x2vec/flow.eta;
    x3hat       = x3vec/flow.eta;
    
    Vplot       = V;
    u_hat       = sqrt(Vplot.ux.^2+Vplot.uy.^2+Vplot.uz.^2) / flow.u_prime;
    omega_hat   = squeeze(Vplot.omega(c,:,:,:)) * flow.tau_eta;
    enst_hat    = Vplot.QW*4 * flow.tau_eta^2;
    
    c_lim       = [0 4];
    cmap        = brewermap(64,'PuBu');
    colormap(gca, cmap);
    hold on;
        
    
    if showpart
        mcolor=[0 0 0]*.8;
        h_scat = plot3(xp_hat(1,rng), xp_hat(2,rng), xp_hat(3,rng), 'o', 'color', mcolor, 'markerfacecolor', mcolor, 'markersize', 2);
    end
    
    if showpartvec
        h_quiv = quiver3(xp_hat(1,rng), xp_hat(2,rng), xp_hat(3,rng), ...
            scale*up(1,rng), scale*up(2,rng), scale*up(3,rng), 0, 'k-');
        set(h_quiv, 'linewidth', 1);
    end
    
    % slices
    if showslice
        h_slice = slicen(x1hat, x2hat, x3hat, enst_hat, x1hat(r1slice), x2hat(r2slice), x3hat(r3slice));
        set(h_slice, 'EdgeColor', 'none', 'FaceColor', 'interp');
    end
    
    if showvec
        % velocity on slices
        % y-z plane
        r1=r1slice;
        r2=1:vecskip:n_grid(2);
        r3=1:vecskip:n_grid(3);
        quiver3sc(x1m_hat(r1,r2,r3),x2m_hat(r1,r2,r3),x3m_hat(r1,r2,r3), ...
            0*Vplot.ux(r1,r2,r3), Vplot.uy(r1,r2,r3), Vplot.uz(r1,r2,r3), scale, 'k');
        % x-z plane
        r1=1:vecskip:n_grid(1);
        r2=r2slice;
        r3=1:vecskip:n_grid(3);
        quiver3sc(x1m_hat(r1,r2,r3),x2m_hat(r1,r2,r3),x3m_hat(r1,r2,r3), ...
            Vplot.ux(r1,r2,r3), 0*Vplot.uy(r1,r2,r3), Vplot.uz(r1,r2,r3), scale, 'k');
        % x-y plane
        r1=1:vecskip:n_grid(1);
        r2=1:vecskip:n_grid(2);
        r3=r3slice;
        quiver3sc(x1m_hat(r1,r2,r3),x2m_hat(r1,r2,r3),x3m_hat(r1,r2,r3), ...
            Vplot.ux(r1,r2,r3), Vplot.uy(r1,r2,r3), 0*Vplot.uz(r1,r2,r3), scale, 'k');
    end
    
    if showsurf
        enst_max  = max(enst_hat, [], 'all');  
        enst_levels= [3];%[.2 .5]* enst_max;
        h_surf  = [];
        for n = 1 : length(enst_levels)
            fv      = isosurfacend(x1m_hat, x2m_hat, x3m_hat, enst_hat, enst_levels(n));
            fv_caps = isocapsnd(x1m_hat, x2m_hat, x3m_hat, enst_hat, enst_levels(n));
            n_verts =size(fv.vertices,1);
            nc  = isocolorsnd(x1m_hat, x2m_hat, x3m_hat, enst_hat, fv.vertices);
            h_surf(n) = patch(fv, 'FaceColor', 'interp', ...
                'EdgeColor', 'none', ...
                'FaceVertexCData', nc);
            patch(fv_caps, 'EdgeColor', 'none', 'FaceColor', [.2 .2 .2]);
        end
    end

    if showvol
        vol3d('cdata', enst_hat, 'xdata', x1hat([1 end]), 'ydata', x2hat([1 end]), 'zdata', x3hat([1 end]))
    end
    
    clim(c_lim);
    axis equal xy;
    %view(45,-60);
    view(-130,30);
    %camup([1 0 0]);
    box on;
    ylabel('$x_2/\eta$', 'interpreter', 'latex', 'fontsize', font_size);
    xlabel('$x_1/\eta$', 'interpreter', 'latex', 'fontsize', font_size);
    zlabel('$x_3/\eta$', 'interpreter', 'latex', 'fontsize', font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    
    %cb=colorbar;
    %title(cb,'$v^+$', 'interpreter', 'latex', 'fontsize', font_size);
    %set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
    set(gcf,'color','w');
    xlim(x1hat([1 end])+[-1 1]*3);
    ylim(x1hat([1 end])+[-1 1]*3);
    zlim(x1hat([1 end])+[-1 1]*3);
    
    camlight headlight;
    %camlight(30,-60)
    lighting gouraud;
    material dull;
end

%% display slice in 2D
if b_plot_reconstruction_2D
    figure(fig_offset+2);
    clf;

    %layout = tiledlayout(1,2,'Padding','compact','TileSpacing','compact');
    c = 3;
    ix3=32;
    scale=3;
    %cmap=redblue;
    cmap=brewermap(64,'PuBu');
    
    %% 2D quiver plot with velocity error
    %nexttile;
    %bg =squeeze(V.omega(c,:,:,ix3))*flow.tau_eta;
    bg = sqrt(sum(ui_error(:,:,ix3,:).^2,4)) / flow.u_prime;
    %bg = sqrt(sum(ui_uncertainty(:,:,ix3,:),4))/ flow.u_prime;
    
    % background
    h = pcolor(x2vec/flow.eta, x1vec/flow.eta, bg);
    set(h,'edgecolor', 'none', 'FaceColor', 'interp');
    hold on;
    % reconstructed vectors
    rx   = 1 : 2 : length(x1vec);
    ry   = 1 : 2 : length(x1vec);
    % reference vectors
    href = quiversc(x2m(rx,ry,ix3)/flow.eta, x1m(rx,ry,ix3)/flow.eta, ui_ref(rx,ry,ix3,2), ui_ref(rx,ry,ix3,1), scale, 'k', 'color', [1 1 1]*.5);
    % recon
    h    = quiversc(x2m(rx,ry,ix3)/flow.eta, x1m(rx,ry,ix3)/flow.eta, ui_recon(rx,ry,ix3,2), ui_recon(rx,ry,ix3,1), scale, 'k');
    
    % data points
    mindist=mean(diff(x3vec))*2;
    rng=rangesearch(xp(3,:)', x3vec(ix3), mindist);
    rng=rng{1};
    plot(xp(2,rng)/flow.eta, xp(1,rng)/flow.eta, 'ro', 'markerfacecolor', 'r', 'markersize', 4);
    
    axis equal xy;
    cb=colorbar;
    colormap(cmap);
    clim([0 1]*.5);
    %clim([-1 1]*4);
    ylim((x2vec([1 end])+[-1 1]*.01)/flow.eta);
    xlim((x1vec([1 end])+[-1 1]*.01)/flow.eta);
    title(cb,'$|\Delta u|/u''$', 'interpreter', 'latex', 'fontsize', font_size);
    %title(cb,'$\omega_3 \tau_\eta$', 'interpreter', 'latex', 'fontsize', font_size);
    set(cb,'TickLabelInterpreter','latex','fontsize',font_size);

    ylabel('$x_2/\eta$', 'interpreter', 'latex', 'fontsize', font_size);
    xlabel('$x_1/\eta$', 'interpreter', 'latex', 'fontsize', font_size);
    %title('Reconstruction Uncertainty', 'interpreter', 'latex', 'fontsize', font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    set(gcf,'color','w');

    %{
    %% same slice with uncertainty and particles
    nexttile;
    %bg =squeeze(V.omega(c,:,:,ix3))*flow.tau_eta;
    %bg =sqrt(sum(ui_error(:,:,ix3,:).^2,4)) / flow.u_prime;
    bg = sqrt(sum(ui_uncertainty(:,:,ix3,:),4))/ flow.u_prime;
    
    % background
    h = pcolor(x2vec/flow.eta, x1vec/flow.eta, bg);
    set(h,'edgecolor', 'none', 'FaceColor', 'interp');
    hold on;
    % reconstructed vectors
    rx   = 1 : 2 : length(x1vec);
    ry   = 1 : 2 : length(x1vec);
    %h    = quiver(x2m(rx,ry,ix3), x1m(rx,ry,ix3), ui_recon(rx,ry,ix3,2), ui_recon(rx,ry,ix3,1), scale, 'r');
    % reference vectors
    %href = quiver(x2m(rx,ry,ix3), x1m(rx,ry,ix3), ui_ref(rx,ry,ix3,2), ui_ref(rx,ry,ix3,1), scale, 'k');
    % data points
    plot(xp(2,rng)/flow.eta, xp(1,rng)/flow.eta, 'ko', 'markerfacecolor', 'k', 'markersize', 4);
    
    axis equal xy;
    cb=colorbar;
    cmap=brewermap(64,'PuBu');
    colormap(cmap);
    clim([0 1]*.25);
    %clim([-1 1]*4);
    ylim((x2vec([1 end])+[-1 1]*.01)/flow.eta);
    xlim((x1vec([1 end])+[-1 1]*.01)/flow.eta);
    title(cb,'$\sigma/ u''$', 'interpreter', 'latex', 'fontsize', font_size);
    set(cb,'TickLabelInterpreter','latex','fontsize',font_size);

    ylabel('$x_2/\eta$', 'interpreter', 'latex', 'fontsize', font_size);
    xlabel('$x_1/\eta$', 'interpreter', 'latex', 'fontsize', font_size);
    %title('Reconstruction Uncertainty', 'interpreter', 'latex', 'fontsize', font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    set(gcf,'color','w');
    %}
end

%% Reynolds stress
if b_plot_reynolds_stress
    figure(fig_offset+3);
    clf;
    cmap = brewermap(5,'Dark2');
    
    for c = 1 : 3
        legstr=sprintf('$u_%d$', c);
        plot(x1vec, uiuj_ref(:,c,c) / flow.u_prime^2, 'o-', 'color', cmap(c,:), 'DisplayName', legstr);
        hold on;
        plot(x1vec, uiuj_recon(:,c,c) / flow.u_prime^2, 's-', 'color', cmap(c,:), 'DisplayName', legstr);
    end
    xlabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
    ylabel('$\langle u_i'' u_j''\rangle^+$', 'interpreter', 'latex', 'fontsize', font_size);
    set(legend, 'interpreter', 'latex', 'location', 'northeast', 'fontsize', font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
end

%% reconstruction error
if b_plot_error_variance
    figure(fig_offset+4);
    %clf;
    cmap=brewermap(5,'Dark2');
    idx = find(n_downsample==[2 8 32]);
    color=cmap(idx,:);
    
    mse     = mean(double(ui_mse_profile),2);
    mse_ctr = mean(mse([32 33]));
    x1_10   = fsolve(@(x) interp1(x1vec,mse-1.1*mse_ctr,x), x1vec(1  ), optimoptions('fsolve','Display','off'));
    x1_10(2)= fsolve(@(x) interp1(x1vec,mse-1.1*mse_ctr,x), x1vec(end), optimoptions('fsolve','Display','off'));
    mse_10  = interp1(x1vec,mse, x1_10);

    mse_lb  = mse-min(ui_mse_profile,[],2);
    mse_ub  = max(ui_mse_profile,[],2)-mse;
    
    legstr = sprintf('$\\ell_p = %0.1f \\eta$', rho_p_mean^(-1/3)/flow.eta);
    plot(x1vec/box_size, mse/flow.u_prime^2, ...
       'o-', 'color', color, 'DisplayName', legstr);
    %errorbar(x1vec/box_size, mse/flow.u_prime^2, ...
    %    mse_lb/flow.u_prime^2, ...
    %    mse_ub/flow.u_prime^2, '+-', 'color', color, 'DisplayName', legstr);
    hold on;
    plot(x1_10/box_size, mse_10/flow.u_prime^2, 'o', ...
        'HandleVisibility', 'off', ...
        'color', color, 'markerfacecolor', color);
    plot([0 1] + 1*[1 -1]*rho_p_mean^(-1/3)/box_size, mse_10/flow.u_prime^2, 'ks', ...
        'MarkerFaceColor', 'k', ...
        'HandleVisibility', 'off');
    var_u  = mean(ui_uncertainty_profile,2);
    legstr = 'Uncertainty';%sprintf('Uncertainty $\\ell_p = %0.1f \\eta$', rho_p_mean^(-1/3)/flow.eta);
    %legstr = sprintf('Uncertainty $\\rho_p \\approx %0.1f \\times 10^{-3}$', rho_p_mean*flow.eta^3*1e3);;
    plot(x1vec/box_size, var_u/flow.u_prime^2, '-',  'linewidth', 2, 'color', color, 'DisplayName', legstr);
    
    %for c = []% 1 :3
    %    legstr = sprintf('$u_%d, N_p \\approx %0.0f$', c, n_p_mean);
    %    plot(x1vec, ui_rmse_profile(:,c), '+-', 'color', cmap(c,:), 'DisplayName', legstr);
    %    hold on;
    %    plot(x1vec, sqrt(max(0, ui_uncertainty_profile(:,c))), '-',  'linewidth', 2, 'color', cmap(c,:), 'DisplayName', legstr);
    %end
    xlabel('$x_1/L$', 'interpreter', 'latex', 'fontsize', font_size);
    ylabel('$\langle \Delta u^2 \rangle/{u''}^2$', 'interpreter', 'latex', 'fontsize', font_size);
    set(legend, 'interpreter', 'latex', 'location', 'north', 'fontsize', font_size, 'NumColumns',2);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    set(gca,'xtick',0:0.2:1);
    ylim([0.001 0.1]);
    set(gca,'yscale','log');
end

%% signal to noise ratio
if b_plot_snr
    figure(fig_offset+5);
    clf;
    for c = 1 :3
        legstr = sprintf('$u_%d, \\rho_p = %0.1f \\times 10^{3}$', c, rho_p_mean/1e3);
        snr = 10 * log10(uiuj_ref(:,c,c) ./ ui_rmse_profile(:,c).^2);
        plot(yplus, snr, '.-', 'color', cmap(c,:), 'DisplayName', legstr);
        hold on;
    end
    xlim([.1 yplus(end)]);
    xlabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
    ylabel('SNR [dB] $10 \log_{10}\left(\langle u^2\rangle / \langle \Delta u^2 \rangle\right)$', 'interpreter', 'latex', 'fontsize', font_size);
    set(legend, 'interpreter', 'latex', 'location', 'northwest', 'fontsize', font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    set(gca,'xscale','log');
end

%% correlation coefficient
if b_plot_correlation
    figure(fig_offset+7);
    clf;
    cmap = brewermap(5,'Dark2');
    scale= .1;
    for c = 1 : 3
        legstr=sprintf('$u_%d$', c);
        plot(x1vec, uiuj_correl(:,c,c), '.-', 'color', cmap(c,:), 'DisplayName', legstr);
        hold on;
    end
    xlabel('$y^+$', 'interpreter', 'latex', 'fontsize', font_size);
    ylabel('$R_{uu}(y)$', 'interpreter', 'latex', 'fontsize', font_size);
    set(legend, 'interpreter', 'latex', 'location', 'northeast', 'fontsize', font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    ylim([.75 1]);
end

%% power spectrum carpet plot
if b_plot_PSD
    figure(fig_offset+8);
    %clf;
    ix1     = 32;% [4 8 32 64];
    pos     = k_PSD > 0;    
    k_pos   = k_PSD(pos);
    lambda_x= 2*pi./k_pos;
    c       = 3;
    legstr = sprintf('VIC+ $\\ell_p = %0.1f \\eta$', rho_p_mean^(-1/3)/flow.eta);
    %legstr = sprintf('$\\rho_p\\eta^3 \\approx %0.1f \\times 10^{-3}$', 1e3*rho_p_mean*flow.eta^3); 
    cmap    = brewermap(6,'Dark2');
    idx     = find(n_downsample == [2 8 32]);
    color   = cmap(idx,:);
    
    %{
    subplot(1,2,1);
    loglog(k_pos*flow.eta, PSD_recon(ix1, pos, c), 'x-', 'DisplayName', legstr);
    hold on;
    loglog(k_pos*flow.eta, PSD_ref(ix1, pos, c), 'k-', 'LineWidth', 1.5, 'DisplayName', 'Ref.');
    
    set(legend,'interpreter','latex','fontsize',font_size);

    %loglog(k_pos*flow.eta, 2e3*k_pos.^(-5/3), 'k--');
    %xlim([10 1000]);
    pbaspect([4/3 1 1]);
    xlabel('$\kappa_1 \eta$','Interpreter','latex','fontsize',font_size);
    ylabel('$E_{11}(\kappa_1)$','Interpreter','latex','fontsize',font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);

    subplot(1,2,2);
    %}

    %semilogx(k_pos*flow.eta, PSD_recon(ix1, pos, 1)./PSD_ref(ix1, pos, 1), 'o-');
    %hold on;

    % average coherence over all velocity components and domain
    coherence = mean(abs(PSD_recon_ref).^2,[1 3]) ./ mean(PSD_recon.*PSD_ref, [1 3]);
    coherence = double(coherence);
    l_seeding = box_size / n_p_mean^(1/3);
    k_seeding = pi/l_seeding;
    k_50      = fsolve(@(k)interp1(k_pos,coherence(1,pos),k)-0.5, k_seeding);
    fprintf('-3dB point at %f, predicted %f\n', k_50, k_seeding);
    coherence0= interp1(k_pos, coherence(1, pos), k_seeding);

    semilogx(k_pos*flow.eta, coherence(1, pos), '+-', 'DisplayName', legstr, 'color', color);
    hold on;
    %semilogx(k_seeding*flow.eta, coherence0, 'o', 'markerfacecolor', color, 'color', color, 'HandleVisibility', 'off');
    semilogx([1 1]*k_seeding*flow.eta, [0 1], ':', 'color', color, 'HandleVisibility', 'off');

    semilogx(k_pos([1 end])*flow.eta, [.5 .5], 'k--', 'HandleVisibility','off');
    %xlim([10 1000]);
    pbaspect([4/3 1 1]);
    xlabel('$\kappa \eta$','Interpreter','latex','fontsize',font_size);
    ylabel('$|E_{u\hat{u}}|^2 / E_{uu}E_{\hat{u}\hat{u}}$','Interpreter','latex','fontsize',font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    set(legend,'interpreter','latex','fontsize',font_size,'location','southwest');
end

%% plot z-score histogram
if b_plot_z_score
    figure(fig_offset+9);
    clf;
    % CDF of standardised error
    z_score_cdf = [0 cumsum(z_score_hist)] / sum(z_score_hist);
    l_seeding=rho_p_mean^(-1/3);
    legstr = sprintf('$\\ell_p = %0.1f\\eta$', l_seeding/flow.eta);
    plot(z_score_edges, z_score_cdf, 'o-', 'color', color, 'DisplayName', legstr);
    hold on;
    % normal distribution for reference
    plot(z_score_bins, normcdf(z_score_bins,0,1), 'k-', 'LineWidth', 1.5, 'DisplayName', '$\mathcal{N}(0,1)$');
    
    % 95% confidence interval
    plot([-5 5], normcdf(-2,0,1)*[1 1], 'k--', 'HandleVisibility', 'off');
    plot([-5 5], normcdf(+2,0,1)*[1 1], 'k--', 'HandleVisibility', 'off');

    xlim([-4 4]);
    ylim([0 1]);
    
    set(gca,'xtick',-5:5);
    set(gca,'ytick', 0:.1:1);
    pbaspect([4/3 1 1]);
    xlabel('$z = \Delta u / \sigma_u$','Interpreter','latex','fontsize',font_size);
    ylabel('$F(z)$','Interpreter','latex','fontsize',font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    set(legend,'interpreter','latex','fontsize',font_size,'location','west');
end
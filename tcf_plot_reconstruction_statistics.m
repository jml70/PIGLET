addpath([pwd '/../shenfun/'])
makepath;

%% input parameters
src_dir                 = 'L:\shenfun\Re180\';
dset_id                 = 3;
n_downsample            = 32;
maybeclf                = @() gcf;

switch(dset_id)
case 1
    recon_stat_pat      = '%s/downsample%dx/noise0/epoch3/kriging_statistics.mat';
    fig_offset          = 0;
    fig_dir             = sprintf('./article/tcf/downsample%dx/kriging-noise0-epoch4/', n_downsample);
    marker              = 'x-';
    dset                = 'Kriging';
case 2
    recon_stat_pat      = '%s/downsample%dx/t050000/noise1-old/kriging_statistics.mat';
    fig_offset          = 10;
    fig_dir             = sprintf('./article/tcf/downsample%dx/kriging-noise1-old/', n_downsample);
    marker              = 's-';
    dset                = 'Kriging Noisy';
case 3
    recon_stat_pat      = '%s/downsample%dx/noise0/vicplus/kriging_statistics.mat';
    fig_offset          = 20;
    fig_dir             = sprintf('./article/tcf/downsample%dx/vicplus-noise0/', n_downsample);
    marker              = '+-';
    dset                = 'VIC+';
case 4
    recon_stat_pat      = '%s/downsample%dx/t050000/noise1/vicplus/kriging_statistics.mat';
    fig_offset          = 30;
    fig_dir             = sprintf('./article/tcf/downsample%dx/vicplus-noise1/', n_downsample);
    marker              = 'x-';
    dset                = 'VIC+ Noisy';
otherwise
    error('unrecognised dataset %s', dset);
end
cmap                    = brewermap(6, 'Dark2');
cmapidx                 = (log2(n_downsample)-1)/2 + 1;
markercolour            = cmap(cmapidx,:);

font_size               = 20;
b_plot_reconstruction_3D= false;
b_plot_reconstruction_2D= false;
b_plot_mean_velocity    = false;
b_plot_PSD              = true;
b_plot_reynolds_stress  = false;
b_plot_error_variance   = true;
b_plot_error_variance_xy= false;
b_plot_error_variance_yz= false;
b_plot_vorticity_variance=false;
b_plot_snr              = false;
b_plot_correlation      = false;

%% create figure directory
fprintf('Statistics for case: %s\n', dset);
fprintf('Figures saved to:    %s\n', fig_dir);
if ~exist(fig_dir,'dir')
    mkdir(fig_dir);
end

%% load data
stat_file               = sprintf(recon_stat_pat, src_dir, n_downsample);
fprintf('loading statistics from %s\n', stat_file);
load(stat_file);

%% load simulation information
sim_file        = sprintf('%s/%s.h5', src_dir, simname);
fprintf('loading simulation from %s\n', sim_file);
info            = shenfun_read_parameters(sim_file);
flow            = info.flow;

%% evaluate velocity gradients
V               = struct('winCtrsX', x1vec, 'winCtrsY', x2vec, 'winCtrsZ', x3vec, ...
    'ux', ui_recon(:,:,:,1), 'uy', ui_recon(:,:,:,2), 'uz', ui_recon(:,:,:,3));
Vref            = struct('winCtrsX', x1vec, 'winCtrsY', x2vec, 'winCtrsZ', x3vec, ...
    'ux', ui_ref(:,:,:,1), 'uy', ui_ref(:,:,:,2), 'uz', ui_ref(:,:,:,3));

V               = gradient_fun(V, @gradient3, {'QA', 'QW'});
Vref            = gradient_fun(Vref, @gradient3, {'QA', 'QW'});

%% display reconstruction in 3D
if b_plot_reconstruction_3D
    figure(fig_offset+1);
    clf;
    scale=0.04;
    rng=1:min(1000,n_p_recon);
    c=2;

    Vplot=V;
    omega_hat = squeeze(Vplot.omega(c,:,:,:)) * flow.tau_nu;
    enst_hat  = Vplot.QW*4 * flow.tau_nu^2;

    %h_scat = scatter3(xp(1,rng), xp(2,rng), xp(3,rng), 12*ones(size(rng)), up(c,rng));
    %set(h_scat,'MarkerFaceColor','flat');
    h_scat = plot3(xp(1,rng), xp(2,rng), xp(3,rng), 'ko', 'markerfacecolor','k', 'markersize', 2);

    hold on;
    h_quiv = quiver3sc(xp(1,rng), xp(2,rng), xp(3,rng), ...
        up(1,rng), up(2,rng), up(3,rng), scale, 'k-');
    
    i3=n_grid(3);%round(n_grid(3)/2);
    x2slice=linspace(x2vec(1),x2vec(end),5);
    h_slice = slicen(x1vec, x2vec, x3vec, omega_hat, x1vec([1]), x2slice, x3vec(i3));
    set(h_slice, 'EdgeColor', 'k', 'FaceColor', 'interp');

    %{
    enst_max  = 3;%max(enst_hat, [], 'all');  
    enst_levels= [.03 .05]* enst_max;
    h_surf  = [];
    for n = 1 : length(enst_levels)
        fv  = isosurfacend(x1m, x2m, x3m, enst_hat, enst_levels(n));
        n_verts=size(fv.vertices,1);
        nc  = isocolorsnd(x1m, x2m, x3m, omega_hat, fv.vertices);
        h_surf(n) = patch(fv, 'FaceColor', 'interp', ...
            'EdgeColor', 'none', ...
            'FaceVertexCData', nc);
    end
    %}
    
    axis equal xy;
    axis(domain_lim(:))
    %view(50,20);
    %camup([1 0 0]);
    view(30,-60);
    camup([1 0 0]);
    
    box on;
    xlabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
    ylabel('$x/h$', 'interpreter', 'latex', 'fontsize', font_size);
    zlabel('$z/h$', 'interpreter', 'latex', 'fontsize', font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    cb=colorbar;
    caxis([-1 1]*.25);
    colormap(redblue);
    set(gcf,'color','w');

    title(cb,'$\omega_x^+$', 'interpreter', 'latex', 'fontsize', font_size);
    set(cb,'TickLabelInterpreter','latex','fontsize',font_size);

    camlight headlight;
    camlight(30,-60)
    lighting gouraud;
end

%% display slice in 2D
if b_plot_reconstruction_2D
    figure(fig_offset+2);
    clf;
    c = 2;
    ix3=find(x3vec==0);
    
    bg = ui_error(:,:,ix3,c);
    bg = squeeze(V.omega(c,:,:,ix3))*flow.tau_nu;
    bg = squeeze(V.omega(c,:,:,ix3)-Vref.omega(c,:,:,ix3))*flow.tau_nu;
    
    % background
    h = pcolor(x2vec, x1vec, bg);
    set(h,'edgecolor', 'none', 'FaceColor', 'interp');
    hold on;
    % reconstructed vectors
    quiver(x2m(:,:,ix3), x1m(:,:,ix3), ui_recon(:,:,ix3,2), ui_recon(:,:,ix3,1), 'r-');
    % reference vectors
    quiver(x2m(:,:,ix3), x1m(:,:,ix3), ui_ref(:,:,ix3,2), ui_ref(:,:,ix3,1), 'k-');
    % data points
    plot(xp(2,:), xp(1,:), 'ko', 'markerfacecolor', 'k', 'markersize', 2);
    
    axis equal tight xy;
    cb=colorbar;
    colormap(redblue);
    clim([-1 1]*.5);
    ylim(domain_lim(:,1));
    xlim(domain_lim(:,2));
    %title(cb,'$\Delta u/U_b$', 'interpreter', 'latex', 'fontsize', font_size);
    title(cb,'$\omega_x^+$', 'interpreter', 'latex', 'fontsize', font_size);
    set(cb,'TickLabelInterpreter','latex','fontsize',font_size);

    ylabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
    xlabel('$x/h$', 'interpreter', 'latex', 'fontsize', font_size);
    %title('Reconstruction Error', 'interpreter', 'latex', 'fontsize', font_size);
    title('Streamwise Vorticity', 'interpreter', 'latex', 'fontsize', font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
end

%% display error distribution in 2D
if b_plot_error_variance_yz
    figure(fig_offset+11);
    clf;
    c = 2;
    ix1 = knnsearch(x1vec(:), -0.5);
    
    bg = {squeeze(mean(ui_error_ms(:,:,:,c), 1)) / flow.u_tau^2, ...
          squeeze(ui_error_ms(ix1,:,:,c)       ) / flow.u_tau^2};
    bg_lim=[1;0.2];
    layout=tiledlayout('flow');

    for tile = 1 : length(bg)
        nexttile
        % background
        h = pcolor(x2vec, x3vec, bg{tile}');
        set(h,'edgecolor', 'none', 'FaceColor', 'interp');
        hold on;
        
        axis equal tight xy;
        cb=colorbar;
        colormap(jet);
        clim([0 1]*bg_lim(tile));
        xlim(domain_lim(:,2));
        ylim(domain_lim(:,3));
        title(cb,'$\langle\Delta u\rangle^2/u_\tau$', 'interpreter', 'latex', 'fontsize', font_size);
        set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
    
        ylabel('$x_3/h$', 'interpreter', 'latex', 'fontsize', font_size);
        xlabel('$x_2/h$', 'interpreter', 'latex', 'fontsize', font_size);
        title('Reconstruction Error', 'interpreter', 'latex', 'fontsize', font_size);
        %title('Streamwise Vorticity', 'interpreter', 'latex', 'fontsize', font_size);
        set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    end
end

%%
if b_plot_error_variance_xy
    figure(fig_offset+10);
    clf;
    c = 2;
    ix3=find(x3vec==0);
    
    bg = mean(ui_error_ms(:,:,:,c), 3) / flow.u_tau^2;
    
    % background
    h = pcolor(x2vec, x1vec, bg);
    set(h,'edgecolor', 'none', 'FaceColor', 'interp');
    hold on;
    
    axis equal tight xy;
    cb=colorbar;
    colormap(jet);
    clim([0 1]);
    ylim(domain_lim(:,1));
    xlim(domain_lim(:,2));
    title(cb,'$\langle\Delta u\rangle^2/u_\tau$', 'interpreter', 'latex', 'fontsize', font_size);
    set(cb,'TickLabelInterpreter','latex','fontsize',font_size);

    ylabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
    xlabel('$x/h$', 'interpreter', 'latex', 'fontsize', font_size);
    title('Reconstruction Error', 'interpreter', 'latex', 'fontsize', font_size);
    %title('Streamwise Vorticity', 'interpreter', 'latex', 'fontsize', font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
end

%% Reynolds stress
if b_plot_reynolds_stress
    figure(fig_offset+3);
    clf;
    cmap = brewermap(5,'Dark2');
    yplus= (x1vec+flow.h)/flow.delta_nu;
    layout=tiledlayout(2,2,'TileSpacing','Compact','Padding','Compact');

    for c = 1 : 3
        nexttile;

        plot(yplus, uiuj_ref(:,c,c) / flow.u_tau^2, '-', 'Linewidth', 2, 'color', cmap(c,:), 'DisplayName', 'Reference');
        hold on;
        legstr = sprintf('%s, $N_p \\approx %0.0f$', dset, round(n_p_mean/100)*100);
        plot(yplus, uiuj_recon(:,c,c) / flow.u_tau^2, marker, 'color', cmap(c,:), 'DisplayName', legstr);

        xlabel('$y^+$', 'interpreter', 'latex', 'fontsize', font_size);
        ystr=sprintf('$\\langle u_%d'' u_%d''\\rangle^+$', c, c);
        ylabel(ystr, 'interpreter', 'latex', 'fontsize', font_size);
        set(legend, 'interpreter', 'latex', 'location', 'northeast', 'fontsize', font_size);
        set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
        %set(gca,'xscale','log');
        pbaspect([4/3 1 1]);
        xlim([0 180]);
    end
    savefig(gcf, [fig_dir, 'reynolds_stress_profile.fig']);
end

%% reconstruction velocity error
if b_plot_error_variance
    figure(fig_offset+4);
    maybeclf;
    cmap = brewermap(5,'Dark2');
    if isempty(findobj(gcf,'type','TiledLayout'))
        layout=tiledlayout(1,3,'TileSpacing','Compact','Padding','Compact');
    end
    %yplus= (x1vec+flow.h)/flow.delta_nu;
    
    yplus = x1vec/flow.h;
    
    corder = [2 1 3];
    for p = 1 : 3
        c = corder(p);
        nexttile(p);
        legstr = sprintf('%s, $N_p \\approx %0.0f$', dset, round(n_p_mean/100)*100);
        plot(yplus, ui_mse_profile(:,c)/flow.u_tau^2, marker, ...
            'color', markercolour, ...
            'DisplayName', legstr, ...
            'LineWidth', 1.5);
        hold on;
        legstr = sprintf('%s, $N_p \\approx %0.0f$', 'Uncertainty', round(n_p_mean/100)*100);
        plot(yplus, ui_uncertainty_profile(:,c)/flow.u_tau^2, '-', ...
            'color', markercolour, ...
             'DisplayName', legstr, ...
             'LineWidth', 1.5);
        hold on;

        pbaspect([4/3 1 1]);
        xlabel('$x_2/h$', 'interpreter', 'latex', 'fontsize', font_size);
        ystr=sprintf('$\\langle \\Delta u_%d^2 \\rangle^+$', c);
        ylabel(ystr, 'interpreter', 'latex', 'fontsize', font_size);
        
        set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
        %set(gca,'xscale','log');
        xlim(yplus([1 end]));
        ylim([0 1].*ylim);
    end

    set(legend, 'interpreter', 'latex', 'location', 'northeast', 'fontsize', font_size);
    
    savefig(gcf, [fig_dir 'velocity_mean_square_error.fig']);
end

%% reconstruction vorticity error
if b_plot_vorticity_variance
    figure(fig_offset+5);
    clf;
    yplus=(1+x1vec)/flow.delta_nu;
    cmap = brewermap(5,'Dark2');
    tau_norm = flow.tau_nu;%flow.u_tau/flow.h;
    layout=tiledlayout(1,3,'TileSpacing','Compact','Padding','Compact');
    abc={'b','a','c'};
    for c = [2 1 3]
        nexttile;
        
        plot(yplus, (wiwj_ref(:,c,c)*tau_norm^2), 'k-', 'Linewidth', 2, 'DisplayName', 'Reference');
        hold on;
        legstr = sprintf('%s, $N_p \\approx %0.0f$', dset, round(n_p_mean/100)*100);
        plot(yplus, (wiwj_recon(:,c,c)*tau_norm^2), marker, 'color', markercolour, 'DisplayName', legstr);

        legstr = sprintf('%s error, $N_p \\approx %0.0f$', dset, round(n_p_mean/100)*100);
        plot(yplus, (wiwj_error(:,c,c)*tau_norm^2), marker, 'color', markercolour, 'DisplayName', legstr);
    
        ystr = sprintf('$\\langle \\Delta \\omega_%d^2 \\rangle^+$', c);
        tstr = sprintf('(%c) $\\omega_%d$', abc{c}, c);
        xlabel('$y^+$', 'interpreter', 'latex', 'fontsize', font_size);
        ylabel(ystr, 'interpreter', 'latex', 'fontsize', font_size);
        title(tstr, 'interpreter', 'latex', 'fontsize', font_size);
        set(legend, 'interpreter', 'latex', 'location', 'northeast', 'fontsize', font_size);
        set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
        %set(gca,'xscale','log');
        xlim([0 180]);
        pbaspect([4/3 1 1]);
    end
    
    savefig(gcf, [fig_dir 'vorticity_mean_square_error.fig']);
end

%% signal to noise ratio
if b_plot_snr
    figure(fig_offset+6);
    clf;
    for c = 1 :3
        legstr = sprintf('$\\omega_%d, N_p \\approx %0.0f$', c, round(n_p_mean/100)*100);
        snr = 10 * log10(uiuj_ref(:,c,c) ./ uiuj_error(:,c,c));
        plot(yplus, snr, '.-', 'color', cmap(c,:), 'DisplayName', legstr);
        hold on;
    end
    xlim([0 yplus(end)]);
    xlabel('$y/h$', 'interpreter', 'latex', 'fontsize', font_size);
    ylabel('SNR [dB]', 'interpreter', 'latex', 'fontsize', font_size);
    set(legend, 'interpreter', 'latex', 'location', 'northwest', 'fontsize', font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    %set(gca,'xscale','log');
end

%% correlation coefficient
if b_plot_correlation
    figure(fig_offset+7);
    clf;
    cmap = brewermap(5,'Dark2');
    yplus= x1vec;% (x1vec+flow.h)/flow.delta_nu;
    scale= .1;
    for c = 1 : 3
        legstr = sprintf('$u_%d, N_p \\approx %0.0f$', c, round(n_p_mean/100)*100);
        plot(yplus, uiuj_correl(:,c,c), '.-', 'color', cmap(c,:), 'DisplayName', legstr);
        hold on;
        legstr = sprintf('$\\omega_%d, N_p \\approx %0.0f$', c, round(n_p_mean/100)*100);
        %plot(yplus, wiwj_correl(:,c,c), '+-', 'color', cmap(c,:), 'DisplayName', legstr);
    end
    xlabel('$x_2/h$', 'interpreter', 'latex', 'fontsize', font_size);
    ylabel('$R_{uu}(x_2)$', 'interpreter', 'latex', 'fontsize', font_size);
    %ylabel('$R_{\omega\omega}(y)$', 'interpreter', 'latex', 'fontsize', font_size);
    set(legend, 'interpreter', 'latex', 'location', 'southwest', 'fontsize', font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    %set(gca,'xscale','log');
    ylim([.75 1]);
    pbaspect([4/3 1 1]);
end

%% power spectrum carpet plot
if b_plot_PSD
    figure(fig_offset+8);
    clf;
    ix1_range= knnsearch(x1vec(:)+1, [0.05 0.1 0.5 1.0]')';
    pos     = k_PSD > 0;    
    k_pos   = k_PSD(pos);
    lambda_x= 2*pi./k_pos;
    c       = 3;
    
    cmap    = brewermap(6,'Dark2');
    idx     = find(n_downsample == [2 8 32]);
    color   = cmap(idx,:);

    for ix1 = ix1_range
        legstr  = sprintf('$y/h=%0.2f, N_p \\approx %0.0f$', 1+x1vec(ix1)/flow.h, n_p_mean);

        coherence = abs(PSD_recon_ref).^2 ./ (PSD_recon.*PSD_ref);
        l_seeding = prod(domain) / n_p_mean^(1/3);
        k_seeding = pi/l_seeding;
        coherence0= interp1(k_pos, coherence(ix1, pos, 1), k_seeding);
        
        semilogx(k_pos*flow.h, coherence(ix1, pos, 1), marker, 'DisplayName', legstr);
        hold on;
        %semilogx(k_seeding*flow.h, coherence0, 'o', 'markerfacecolor', color, 'color', color, 'HandleVisibility', 'off');
    end

    xlim([1e0 50]);
    pbaspect([4/3 1 1]);
    xlabel('$\kappa h$','Interpreter','latex','fontsize',font_size);
    ylabel('$|E_{u\hat{u}}|^2 / E_{uu}E_{\hat{u}\hat{u}}$','Interpreter','latex','fontsize',font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    set(legend,'interpreter','latex','fontsize',font_size,'location','southwest');
end

%% mean velocity profile
if b_plot_mean_velocity
    figure(fig_offset+9);
    clf;
    yplus= (x1vec+flow.h)/flow.delta_nu;
    
    plot(x1vec, (Ui_recon-Ui_ref)/flow.u_tau, 'LineWidth', 2, 'DisplayName', 'Error');
    %semilogx(yplus, Ui_ref(:,2)/flow.u_tau, 'k.-', 'LineWidth', 2, 'DisplayName', 'Reference');
    %hold on
    %legstr = sprintf('%s $N_p\\approx%0.0f$', dset, round(n_p_mean/100)*100);
    %semilogx(yplus, Ui_recon(:,2)/flow.u_tau, 'ko-', 'DisplayName', legstr);
    xlabel('$y^+$', 'interpreter', 'latex', 'fontsize', font_size);
    ylabel('$\Delta U^+(y)$', 'interpreter', 'latex', 'fontsize', font_size);
    set(legend, 'interpreter', 'latex', 'location', 'northwest', 'fontsize', font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    %set(gca,'xscale','log');
    set(gcf, 'filename', [fig_dir '/mean_velocity_profile.fig']);
    ylim([-1 1]*.05)
end
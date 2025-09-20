addpath([pwd '/../shenfun/'])
addpath([pwd '/../misc/'])
makepath;

%% input parameters
dset_id                 = 3;
cmap                    = brewermap(6, 'Dark2');

src_dir                 = 'L:\shenfun\Re180\';
dset_list               = ...
    {'downsample32x/noise1/360u/epoch5', '$\ell_p = 19\delta_\nu$ full', 'o-', cmap(1,:), 40;
     'downsample8x/noise1/360u/epoch5', '$\ell_p = 12\delta_\nu$ full', 'o-', cmap(2,:), 40;
     'downsample2x/noise1/360u/epoch5', '$\ell_p = 7.7\delta_\nu$ full', 'o-', cmap(3,:), 40;
     'downsample32x/noise1/vicplus', '$\ell_p = 19\delta_\nu$ VIC+', '+-', cmap(1,:), 10;
     'downsample8x/noise1/vicplus', '$\ell_p = 12\delta_\nu$ VIC+', '+-', cmap(2,:), 10;
     'downsample2x/noise1/vicplus', '$\ell_p = 7.7\delta_\nu$ VIC+', '+-', cmap(3,:), 10;
     'downsample32x/noise1/360/reference', '$\ell_p = 19\delta_\nu$ Ref', '*-', cmap(1,:), 40;
     'downsample8x/noise1/360/reference', '$\ell_p = 12\delta_\nu$ Ref', '*-', cmap(2,:), 40;
     'downsample2x/noise1/360/reference', '$\ell_p = 7.7\delta_\nu$ Ref', '*-', cmap(3,:), 40;
     'downsample32x/noise1/360halfres/epoch5', '$\ell_p = 19\delta_\nu$ half', 'x-', cmap(1,:), 40;
     'downsample8x/noise1/360halfres/epoch5', '$\ell_p = 12\delta_\nu$ half', 'x-', cmap(2,:), 40;
     'downsample2x/noise1/360halfres/epoch5', '$\ell_p = 7.7\delta_\nu$ half', 'x-', cmap(3,:), 40};

dset                    = dset_list{dset_id,1};
dset_name               = dset_list{dset_id,2};
marker                  = dset_list{dset_id,3};
markercolour            = dset_list{dset_id,4};
fig_offset              = dset_list{dset_id,5};

fig_dir                 = sprintf('./article/tcf/%s', strrep(dset,'/','_'));
stat_file               = sprintf('%s/%s/kriging_statistics.mat', src_dir, dset);

maybeclf                = @() gcf;

font_size               = 20;
b_plot_reconstruction_3D= false;
b_plot_reconstruction_2D= true;
b_plot_mean_velocity    = false;
b_plot_coherence        = false;
b_plot_coherence_2D     = false;
b_plot_PSD_SNR          = false;
b_plot_reynolds_stress  = false;
b_plot_error_variance   = false;
b_plot_tke_variance     = false;
b_plot_error_variance_xy= false;
b_plot_error_variance_yz= false;
b_plot_vorticity_variance=false;
b_plot_snr              = false;
b_plot_correlation      = false;
b_plot_z_score          = false;

%% create figure directory
fprintf('Statistics for case: %s\n', dset);
fprintf('Figures saved to:    %s\n', fig_dir);
if ~exist(fig_dir,'dir')
    mkdir(fig_dir);
end

%% load data
fprintf('------------------------------------------------------------------\n');
fprintf('loading statistics from %s\n', stat_file);
load(stat_file);
dx3=mean(diff(x3vec));
wi_mse_vav=trapz(x1vec, wi_mse_profile, 1) / diff(x1vec([1 end]));
fprintf('%s\t%s\t%e\t%e\t%e\t%e\t%e\t%e\n', dset, dset_name,ui_mse_vav,wi_mse_vav);
fprintf('\n');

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
    rng=1:min(1000,n_p_recon(end));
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
    c = 3;
    ix3=4;%find(x3vec==0);
    
    %bg = ui_error(:,:,ix3,c);
    %bg = squeeze(V.omega(c,:,:,ix3))*flow.tau_nu;
    %bg = squeeze(V.omega(c,:,:,ix3)-Vref.omega(c,:,:,ix3))*flow.tau_nu;
    %bg = sqrt(sum(V.omega.^2,1))*flow.tau_nu^2;
    %bg = squeeze(bg(:,:,:,ix3));
    %bg = V.uz(:,:,ix3)/flow.u_tau;

    Vplot_ary={V;Vref;V;V};
    bg_ary = {ui_ref(:,:,ix3,c)/flow.u_tau;
              ui_recon(:,:,ix3,c)/flow.u_tau;
              ui_recon(:,:,ix3,c)/flow.u_tau;
              sqrt(max(0,sum(ui_uncertainty(:,:,ix3),4)))/flow.u_tau;};
    titstr_ary = {'Reference'; dset_name; dset_name; 'Uncertainty'};
    clim_ary   = {[-1 1]*3; [-1 1]*3; [-1 1]*3; [0 .4];};
    cb_ary     = {'$u_3/u_\tau$';'$u_3/u_\tau$';'$\sigma/u_\tau$';'$u_3/u_\tau$'};
    showvec    = [1 1 1 0];
    showpart   = [0 0 0 1];
    %layout=tiledlayout(2,2,'TileSpacing','compact','Padding','compact');
    ax          = [];

    for plt=[2]
        ax(plt) = nexttile;
        Vplot=Vplot_ary{plt};
        bg=bg_ary{plt};
        % background
        h = pcolor(x2vec, x1vec, bg);
        set(h,'edgecolor', 'none', 'FaceColor', 'interp');
        hold on;
        if showvec(plt)
            rx=1:2:n_grid(1);
            ry=1:2:n_grid(2);
            quiver(x2m(rx,ry,ix3), x1m(rx,ry,ix3), Vplot.uy(rx,ry,ix3), Vplot.ux(rx,ry,ix3), 'k-');
            % reconstructed vectors
            %quiver(x2m(rx,ry,ix3), x1m(rx,ry,ix3), ui_recon(rx,ry,ix3,2), ui_recon(rx,ry,ix3,1), 'r-');
            % reference vectors
            %quiver(x2m(rx,ry,ix3), x1m(rx,ry,ix3), ui_ref(rx,ry,ix3,2), ui_ref(rx,ry,ix3,1), 'k-');
        end
        
        % data points
        if showpart(plt)
            onslice=abs(xp(3,:)-x3vec(ix3)) < dx3;
            plot(xp(2,onslice), xp(1,onslice), 'ko', 'markerfacecolor', 'k', 'markersize', 4);
        end

        axis equal tight xy;
        colormap(redblue);
        clim(clim_ary{plt});
        ylim(domain_lim(:,1));
        xlim(domain_lim(:,2));
    
        %if plt==1 || plt==3
            ylabel('$x_2/h$', 'interpreter', 'latex', 'fontsize', font_size);
        %end
        %if plt==3 || plt==4
            xlabel('$x_1/h$', 'interpreter', 'latex', 'fontsize', font_size);
        %end
        %title('Reconstruction Error', 'interpreter', 'latex', 'fontsize', font_size);
        %title('Streamwise Vorticity', 'interpreter', 'latex', 'fontsize', font_size);
        %title(titstr_ary{plt}, 'interpreter', 'latex', 'fontsize', font_size);
        set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
        set(gca,'ytick',[-1 0]);
        set(gca,'xtick',0:.5:2);

        if plt == 2 || plt == 4
            cb=colorbar();
            title(cb,cb_ary{plt}, 'interpreter', 'latex', 'fontsize', font_size);
            %title(cb,'$\omega_x^+$', 'interpreter', 'latex', 'fontsize', font_size);
            set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
        end
    end

    colormap(ax(1), redblue);
    colormap(ax(2), redblue);
    colormap(ax(3), redblue);
    colormap(ax(4), brewermap(64,'PuBu'));
    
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
    cmap(4,:)=0;
    yplus= (x1vec+flow.h)/flow.delta_nu;
    %layout=tiledlayout(2,2,'TileSpacing','Compact','Padding','Compact');

    % correct profile with uncertainty estimate
    uiuj_profile = uiuj_recon;
    for c = 1 : 3
        uiuj_profile(:,c,c) = uiuj_profile(:,c,c) + ui_uncertainty_profile(:,c);
    end

    irange=[2 3 1 1];
    jrange=[2 3 1 2];
    for c = 1:4
        i=irange(c);
        j=jrange(c);

        legstr=sprintf('$\\langle u_%d'' u_%d''\\rangle^+$', irange(c), jrange(c));
        plot(yplus, uiuj_ref(:,i,j) / flow.u_tau^2, '-', 'Linewidth', 2, 'color', cmap(c,:), 'DisplayName', legstr);
        hold on;

        plot(yplus, uiuj_profile(:,i,j) / flow.u_tau^2, marker, 'color', cmap(c,:), 'DisplayName', dset_name);

    end

    xlabel('$y^+$', 'interpreter', 'latex', 'fontsize', font_size);
    ylabel('$\langle u_i u_j \rangle/u_\tau^2$', 'interpreter', 'latex', 'fontsize', font_size);
    
    set(legend, 'interpreter', 'latex', 'location', 'northeast', 'fontsize', font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    set(gca,'xscale','log');
    pbaspect([4/3 1 1]);
    xlim([1 180]);
    savefig(gcf, [fig_dir, 'reynolds_stress_profile.fig']);
end

%% reconstruction velocity error
if b_plot_error_variance
    figure(fig_offset+4);
    maybeclf;
    cmap = brewermap(5,'Dark2');
    %if isempty(findobj(gcf,'type','TiledLayout'))
    %    layout=tiledlayout(1,3,'TileSpacing','Compact','Padding','Compact');
    %end
    %yplus= (x1vec+flow.h)/flow.delta_nu;
    yplus = x1vec/flow.h;
    
    corder = [2 1 3];
    for p = 1 : 3
        c = corder(p);
        %nexttile(p);
        legstr = sprintf('$\\langle \\Delta u_%d^2\\rangle$, %s',...
            p, dset_name);
        plot(yplus, ui_mse_profile(:,c)/flow.u_tau^2, marker, ...
            'color', cmap(p,:), ...
            'DisplayName', legstr, ...
            'LineWidth', 1.5);
        hold on;
        if ~any(isnan(ui_uncertainty_profile(:)))
            legstr = sprintf('%s, $N_p \\approx %0.0f$', 'Uncertainty', round(n_p_mean/100)*100);
            plot(yplus, ui_uncertainty_profile(:,c)/flow.u_tau^2, '-', ...
                'color', cmap(p,:), ...
                 'DisplayName', legstr, ...
                 'LineWidth', 1.5);
            hold on;
        end

        pbaspect([4/3 1 1]);
        xlabel('$y^+$', 'interpreter', 'latex', 'fontsize', font_size);
        %ystr=sprintf('$\\langle \\Delta u_%d^2 \\rangle^+$', c);
        ystr = '$\langle \Delta u_i \Delta u_j \rangle/u_\tau^2$';
        ylabel(ystr, 'interpreter', 'latex', 'fontsize', font_size);
        
        set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
        %set(gca,'xscale','log');
        %xlim(yplus([1 end]));
        %ylim([0 1].*ylim);
        xlim([-1 0]);
        set(gca,'yscale','log');
        ylim([1e-2 1]);
    end

    set(legend, 'interpreter', 'latex', 'location', 'northeast', 'fontsize', font_size);
    
    savefig(gcf, [fig_dir 'velocity_mean_square_error.fig']);
end

%% absolute error in velocity
if b_plot_tke_variance
    figure(fig_offset+5);
    maybeclf;
    cmap = brewermap(5,'Dark2');
    if isempty(findobj(gcf,'type','TiledLayout'))
        layout=tiledlayout(1,3,'TileSpacing','Compact','Padding','Compact');
    end
    %yplus= (x1vec+flow.h)/flow.delta_nu;
    yplus = x1vec/flow.h;

    legstr = dset_name;%sprintf('%s, $N_p \\approx %0.0f$', dset, round(n_p_mean/100)*100);
    plot(yplus, sum(ui_mse_profile,2)/flow.u_tau^2, marker, ...
        'color', markercolour, ...
        'DisplayName', legstr, ...
        'LineWidth', 1.5);
    hold on;
    %plot(yplus, sum(ui_flt_mse_profile,2)/flow.u_tau^2, '--', ...
    %    'color', markercolour, ...
    %    'DisplayName', legstr, ...
    %    'LineWidth', 1.5);
    
    if ~any(isnan(ui_uncertainty_profile(:)))
        legstr = sprintf('%s, Uncertainty', dset_name);
        plot(yplus, sum(ui_uncertainty_profile,2)/flow.u_tau^2, '-', ...
            'color', markercolour, ...
             'DisplayName', legstr, ...
             'LineWidth', 1.5);
        hold on;
    end

    tke_ref = 1/2*(uiuj_ref(:,1,1)+uiuj_ref(:,2,2)+uiuj_ref(:,3,3));
    plot(yplus, 2*tke_ref/flow.u_tau^2, '-', ...
            'color', 'k', ...
             'DisplayName', '$\langle u^2 \rangle$ Ref.', ...
             'LineWidth', 1.5);

    pbaspect([4/3 1 1]);
    xlabel('$x_2/h$', 'interpreter', 'latex', 'fontsize', font_size);
    %xlabel('$y^+$', 'interpreter', 'latex', 'fontsize', font_size);
    ystr='$\langle \Delta u^2 \rangle/u_\tau^2$';
    ylabel(ystr, 'interpreter', 'latex', 'fontsize', font_size);
    
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    %set(gca,'xscale','log');
    set(gca,'yscale','log');
    ylim([1e-2 20]);
    %ylim([0 .8]);
    xlim([-1 0]);
    %xlim([1 180]);

    set(legend, 'interpreter', 'latex', 'location', 'northwest', 'fontsize', font_size);
    
    savefig(gcf, [fig_dir 'tke_mean_square_error.fig']);
end

%% reconstruction vorticity error
if b_plot_vorticity_variance
    figure(fig_offset+15);
    maybeclf;
    %yplus=(1+x1vec)/flow.delta_nu;
    yplus=x1vec/flow.h;
    cmap = brewermap(5,'Dark2');
    tau_norm = flow.h/flow.u_tau;
    %layout=tiledlayout(1,3,'TileSpacing','Compact','Padding','Compact');
    abc={'b','a','c'};

    %{
    for c = [2 1 3]
        nexttile;    
        plot(yplus, (wiwj_ref(:,c,c)*tau_norm^2), 'k-', 'Linewidth', 2, 'DisplayName', 'Reference');
        hold on;
        %legstr = sprintf('%s, $N_p \\approx %0.0f$', dset, round(n_p_mean/100)*100);
        %plot(yplus, (wiwj_recon(:,c,c)*tau_norm^2), marker, 'color', markercolour, 'DisplayName', legstr);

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
    %}
    enst_ref    = wiwj_ref(:,1,1)+wiwj_ref(:,2,2)+wiwj_ref(:,3,3);
    enst_error  = wiwj_error(:,1,1)+wiwj_error(:,2,2)+wiwj_error(:,3,3);

    plot(yplus, enst_ref*tau_norm^2, 'k-', 'Linewidth', 2, 'DisplayName', '$\langle \omega^2 \rangle$ Ref.');
    hold on;
    legstr = dset_name;%sprintf('$\\langle \\Delta\\omega^2\\rangle$, %s', dset_name);%sprintf('%s error, $N_p \\approx %0.0f$', dset, round(n_p_mean/100)*100);
    plot(yplus, enst_error*tau_norm^2, marker, 'color', markercolour, 'DisplayName', legstr);
    set(legend, 'interpreter', 'latex', 'location', 'northeast', 'fontsize', font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);

    %set(gca,'xscale','log')
    set(gca,'yscale','log')
    xlabel('$x_2/h$', 'interpreter', 'latex', 'fontsize', font_size);
    ylabel('$\langle \Delta \omega^2\rangle h^2/u_\tau^2$','interpreter', 'latex', 'fontsize', font_size);

    xlim([-1 0]);
    ylim([10 1e4]);
    %xlim([1 180]);
    %ylim([0.8e-3 .2]);
    pbaspect([4/3 1 1])
    
    savefig(gcf, [fig_dir 'vorticity_mean_square_error.fig']);
end

%% signal to noise ratio
if b_plot_snr
    figure(fig_offset+6);
    maybeclf;
    yplus=(1+x1vec)/flow.delta_nu;
    for c = 1 :3
        %legstr = sprintf('$\\omega_%d, N_p \\approx %0.0f$', c, round(n_p_mean/100)*100);
        legstr = sprintf('$u_%d$, %s', c, dset_name);
        %snr = 10 * log10(uiuj_ref(:,c,c) ./ uiuj_error(:,c,c));
        NSR = uiuj_error(:,c,c)./uiuj_ref(:,c,c);
        plot(yplus, NSR, marker, 'color', cmap(c,:), 'DisplayName', legstr);
        hold on;
    end
    %xlim([0 yplus(end)]);
    xlim([1 180]);
    xlabel('$y^+$', 'interpreter', 'latex', 'fontsize', font_size);
    %ylabel('SNR [dB]', 'interpreter', 'latex', 'fontsize', font_size);
    ylabel('$\langle \Delta u_i^2 \rangle/\langle u_i^2\rangle$', 'interpreter', 'latex', 'fontsize', font_size);
    set(legend, 'interpreter', 'latex', 'location', 'northeast', 'fontsize', font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    set(gca,'xscale','log');
    set(gca,'yscale','log');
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

%% coherence spectrum
if b_plot_coherence
    figure(fig_offset+8);
    maybeclf;
    x1target= 0.0938;%[0.0312 0.0938 0.2812];
    ix1_range= knnsearch(x1vec(:)+1, x1target(:))';
    pos     = k_PSD > 0;    
    k_pos   = k_PSD(pos);
    lambda_x= 2*pi./k_pos;
    c       = 3;
    
    jetmap  = brewermap(6,'Dark2');

    % average coherence across measurement domain
    avg_coherence   = abs(mean(PSD_recon_ref, [1 3])).^2 ./ (mean(PSD_recon,[1 3]) .* mean(PSD_ref,[1 3]));
    avg_coherence   = squeeze(avg_coherence);
    % find -3dB point of coherence
    l_seeding       = rho_p_mean.^(-1/3);
    k_seeding       = 1/l_seeding;
    objective       = @(k) interp1(k_pos, avg_coherence(pos), k, 'spline')-0.5;
    k_cutoff        = fsolve(objective, k_seeding);
    fprintf('cutoff wavenumber: %g\n', k_cutoff);
    fprintf('seeding wavenumber:%g\n', k_seeding);

    % fit average coherence
    expmodel        = fittype('exp(-abs(k/k0)^4)', 'independent', 'k', 'coefficients', {'k0'});
    expfit          = fit(k_PSD(:), avg_coherence(:), expmodel, 'StartPoint', 30);

    
    semilogx(k_seeding*flow.h*[1 1], [0 1], ':', 'color', markercolour, 'HandleVisibility','off');
    hold on;

    % show average coherence and its fit
    legstr  = sprintf('Vol. Avg. %s', dset_name);
%     semilogx(k_pos*flow.h, avg_coherence(pos), marker, ...
%         'color', markercolour, ...
%         'markerfacecolor', markercolour, ...
%         'DisplayName', legstr, ...
%         'linewidth',1.5);
%     hold on;
    %legstr  = sprintf('$k_{c} = %0.1f$', expfit.k0);
    %semilogx(k_pos*flow.h, expfit(k_pos), 'k--', 'LineWidth', 2, 'DisplayName', legstr);

    for plt = 1 : length(ix1_range)
        ix1     = ix1_range(plt);   
        %legstr  = sprintf('$y/h=%0.2f$ %s', 1+x1vec(ix1)/flow.h, dset);
        %legstr  = sprintf('$y^+=%0.0f$, %s', x1target(plt)/flow.delta_nu, dset_name);
        legstr = dset_name;

        %coherence = abs(PSD_recon_ref).^2 ./ (PSD_recon.*PSD_ref);
        coherence = abs(mean(PSD_recon_ref, 3)).^2 ./ (mean(PSD_recon,3) .* mean(PSD_ref, 3));
        coherence0= interp1(k_pos, coherence(ix1, pos, 1), k_seeding);
        
        semilogx(k_pos*flow.h, coherence(ix1, pos, 1), marker, ...
            'color', markercolour, ...
            'DisplayName', legstr, ...
            'linewidth',1.5);
        hold on;
        %semilogx(k_seeding*flow.h, coherence0, 'o', 'markerfacecolor', color, 'color', color, 'HandleVisibility', 'off');
    end
    %xlim([1e-1 5])
    xlim([1e0 50]);
    pbaspect([4/3 1 1]);
    xlabel('$\kappa_1 h$','Interpreter','latex','fontsize',font_size);
    %xlabel('$\kappa_1 \ell_p^{1/3}$','Interpreter','latex','fontsize',font_size);
    ylabel('$|E_{u\hat{u}}|^2 / E_{uu}E_{\hat{u}\hat{u}}$','Interpreter','latex','fontsize',font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    set(legend,'interpreter','latex','fontsize',font_size,'location','southwest');
end

%% plot coherence in 2D
if b_plot_coherence_2D
    figure(fig_offset+9);
    clf;
    
    PSD2_ref_vav    = squeeze(mean(PSD2_ref, [1 4]));
    PSD2_recon_vav  = squeeze(mean(PSD2_recon, [1 4]));
    PSD2_recon_ref_vav=squeeze(mean(PSD2_recon_ref, [1 4]));
    coherence_vav   = abs(PSD2_recon_ref_vav).^2 ./ (PSD2_ref_vav .* PSD2_recon_vav);

    % fit Gaussian model of coherence function
    [k2m,k3m]       = ndgrid(k2_PSD,k3_PSD);
    expfit2         = fittype('exp(-(abs(k2/k2cut)+abs(k3/k3cut))^4)', ...
        'independent', {'k2','k3'}, ...
        'coefficients', {'k2cut','k3cut'});
    expmodel2       = fit([k2m(:) k3m(:)], coherence_vav(:), expfit2, 'StartPoint',[30 30]); 
    coherence_fit   = expmodel2(k2m,k3m);

    fprintf('cutoff wavenumber: k2 = %0.2f, k3 = %0.2f\n', expmodel2.k2cut, expmodel2.k3cut);
    fprintf('%s\t%f\t%f\t%f\n', dset, expfit.k0, expmodel2.k2cut, expmodel2.k3cut);
    
    h_meas = surf(fftshift(k2_PSD) * flow.h, ...
        fftshift(k3_PSD) * flow.h, ...
        fftshift(coherence_vav).', ...
        'marker','o', 'markersize',6,'markerfacecolor','k',...
        'facecolor','none');
    hold on;
    h_fit  = surf(fftshift(k2_PSD) * flow.h, ...
        fftshift(k3_PSD) * flow.h, ...
        fftshift(coherence_fit).');

    xlabel('$k_2 h$','Interpreter','latex','fontsize',font_size);
    ylabel('$k_3 h$','Interpreter','latex','fontsize',font_size);
    zlabel('$C(k)$','Interpreter','latex','fontsize',font_size);
    xlim(max(k2_PSD)*[-1 1]);
    ylim(max(k3_PSD)*[-1 1]);
end

%% signal to noise ratio spectrum
if b_plot_PSD_SNR
    figure(fig_offset+8);
    maybeclf;
    x1target=[0.0312 0.0938 0.2812];
    ix1_range= knnsearch(x1vec(:)+1, x1target(:))';
    pos     = k_PSD > 0;    
    k_pos   = k_PSD(pos);
    lambda_x= 2*pi./k_pos;
    c       = 3;
    
    jetmap  = brewermap(6,'Dark2');

    for plt = 1 : length(ix1_range)
        ix1     = ix1_range(plt);   
        %legstr  = sprintf('$y/h=%0.2f$ %s', 1+x1vec(ix1)/flow.h, dset);
        legstr  = sprintf('$y^+=%0.0f$, %s', x1target(plt)/flow.delta_nu, dset_name);

        NSR         = sum(PSD_error,3) ./ sum(PSD_ref,3);
        SNR=1./NSR;
        l_seeding   = prod(domain) / n_p_mean^(1/3);
        k_seeding = pi/l_seeding;
        
        loglog(k_pos*flow.h, SNR(ix1, pos), marker, ...
            'color', jetmap(plt,:), ...
            'DisplayName', legstr, ...
            'linewidth',1.5);
        hold on;
        %semilogx(k_seeding*flow.h, coherence0, 'o', 'markerfacecolor', color, 'color', color, 'HandleVisibility', 'off');
    end

    set(gca,'xtick',[1 3 5 10 30 50]);
    set(gca,'yscale','log');
    xlim([1e0 50]);
    pbaspect([4/3 1 1]);
    xlabel('$\kappa_1 h$','Interpreter','latex','fontsize',font_size);
    ylabel('SNR = $E_{uu}/E_{\Delta\Delta}$','Interpreter','latex','fontsize',font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    set(legend,'interpreter','latex','fontsize',font_size,'location','southwest');
end

%% mean velocity profile
if b_plot_mean_velocity
    figure(fig_offset+9);
    clf;
    yplus= (x1vec+flow.h)/flow.delta_nu;
    
    %plot(x1vec, (Ui_recon-Ui_ref)/flow.u_tau, 'LineWidth', 2, 'DisplayName', 'Error');
    semilogx(yplus, Ui_ref(:,2)/flow.u_tau, 'k-', 'LineWidth', 2, 'DisplayName', 'Reference');
    hold on
    legstr = sprintf('%s $N_p\\approx%0.0f$', dset, round(n_p_mean/100)*100);
    semilogx(yplus, Ui_recon(:,2)/flow.u_tau, marker, ...
        'Color', markercolour, ...
        'LineStyle', 'none', ...
        'DisplayName', dset_name);
    xlabel('$y^+$', 'interpreter', 'latex', 'fontsize', font_size);
    ylabel('$\Delta U^+(y)$', 'interpreter', 'latex', 'fontsize', font_size);
    set(legend, 'interpreter', 'latex', 'location', 'northwest', 'fontsize', font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    %set(gca,'xscale','log');
    set(gcf, 'filename', [fig_dir '/mean_velocity_profile.fig']);
    %ylim([-1 1]*.05)
    pbaspect([4/3 1 1]);
end

%% plot z-score histogram
if b_plot_z_score
    figure(fig_offset+9);
    %clf;
    % CDF of standardised error
    l_seeding = rho_p_mean^(-1/3);
    z_score_cdf = [0 cumsum(z_score_hist)] / sum(z_score_hist);
    legstr = sprintf('$\\ell_p = %0.1f\\delta_\\nu$', l_seeding/flow.delta_nu);
    plot(z_score_edges, z_score_cdf, 'o-', 'color', markercolour, 'DisplayName', legstr);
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

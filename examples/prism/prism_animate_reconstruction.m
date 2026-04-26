addpath([pwd '/../../../misc/']);
addpath([pwd '/../../']);
makepath;

%% input parameters
dataset='gpr';
src_dir             = 'L:\ptvdata\SquarePrism\';
if strcmp(dataset,'vic')
    recon_pat       = '%s/%s/t%05d/VIC+/B00001.mat';
    vid_file        = 'article/DS50_VIC.mp4';
    vid_title       = 'VIC+, 50\%';
    dset            = 'ds50_ts1/';
else
    recon_pat       = '%s/%s/t%05d.mat';
    vid_file        = './DS50_GPR_particles_withprism.mp4';
    vid_title       = '';%'PI-GPR, 10\%';
    dset            = 'ds50_ts1/epoch0/';
end

src_range           = 0 : 134;
fig_offset          = 100;

% settings for video output
font_size           = 28;
vid_height          = 1280;
vid_width           = 720;
vid_frame_rate      = 24;

%% create flow object
flow.U0             = 150; % freestream velocity, mm/s
flow.nu             = 1; % kinematic viscosity, mm^2/s
flow.H              = 50; % prism height, mm
H=flow.H;

%% create figure and video object
figure(fig_offset+1);
clf;
set(gcf, 'Position', [100 100 vid_height vid_width]);
vobj                = VideoWriter(vid_file, 'MPEG-4');
vobj.FrameRate      = vid_frame_rate;
vobj.open();

%% load and draw frames
for sampleid = src_range
    %% load reconstruction
    src_file            = sprintf(recon_pat, src_dir, dset, sampleid);
    fprintf('loading reconstruction from %s\n', src_file);
    ds                  = load(src_file);

    if strcmpi(dataset,'vic')
        % hack to make same 
        ds.x2vec = ds.x2vec(1:end-1);
        ds.ui_recon = ds.ui_recon(:,1:end-1,:,:);
        ds.ui_uncertainty = ds.ui_uncertainty(:,1:end-1,:,:);
    end
    
    x1vec               = ds.x1vec;
    x2vec               = ds.x2vec;
    x3vec               = ds.x3vec;
    xp                  = ds.xp{1};
    up                  = ds.up{1};
    domain_lim          = ds.domain_lim;
    ui_recon            = ds.ui_recon;
    ui_uncertainty      = ds.ui_uncertainty;
    x_cross             = ds.x_cross;
    u_cross_ref         = ds.u_cross_ref;
    u_cross_recon       = ds.u_cross_recon;
    u_cross_uncertainty = ds.u_cross_uncertainty + ds.noiseVariance;
    
    n_p_recon           = size(xp,2);
    n_p_cross           = size(x_cross,2);
    
    n_grid              = [length(x1vec) length(x2vec) length(x3vec)];
    [x1m,x2m,x3m]       = ndgrid(x1vec,x2vec,x3vec);
    
    
    mm_per_vx           = ds.domain(1)/ds.domain_vx(1);
    dt                  = ds.dt;

    %% evaluate velocity gradients
    V               = struct('winCtrsX', x1vec, 'winCtrsY', x2vec, 'winCtrsZ', x3vec, ...
        'ux', ui_recon(:,:,:,1), 'uy', ui_recon(:,:,:,2), 'uz', ui_recon(:,:,:,3));
    V               = gradient_fun(V, @gradient_o2, {'QA', 'QW'});
                    
    %% display reconstruction in 3D
    figure(fig_offset+1);
    clf;

    xp_sel  = ds.xp{1};
    up_sel  = ds.up{1};
    scale   = 0.001;
    c       = 1;
    showsurf= 1;
    showvec = 1;
    showcv  = 0;
    showslice=1;
    
    enst    = squeeze(sum(V.omega.^2,1));
    w_hat   = sqrt(enst) * flow.H / flow.U0;
    Q_hat   = V.QA / (flow.U0/flow.H)^2;
    u_hat   = ui_recon(:,:,:,c)/flow.U0;
    
    %layout=tiledlayout(1,1,'TileSpacing','Compact','Padding','compact');
    %nexttile;
    
    % prism
    % Define cuboid half-dimensions
    hx = 0.5;  % half-width in x
    hy = 0.5;  % half-width in y
    hz = 1.0;  % half-depth in z
    
    % Corner points of cuboid
    X = [-hx -hx -hx -hx  hx  hx  hx  hx];
    Y = [-hy -hy  hy  hy -hy -hy  hy  hy];
    Z = [-hz  hz -hz  hz -hz  hz -hz  hz];
    
    % Faces as sets of 4 vertices
    faces = [1 3 4 2;   % -x face
             5 6 8 7;   % +x face
             1 2 6 5;   % -y face
             3 7 8 4;   % +y face
             1 5 7 3;   % -z face
             2 4 8 6];  % +z face
    
    % Plot cuboid
    patch('Vertices',[X' Y' Z'],'Faces',faces, ...
          'FaceColor',[1 1 1]*0.2, 'EdgeColor','k');
    hold on;
    
    if showvec
        rng=1:min(2000,size(xp_sel,2));
        plot3(xp_sel(1,rng)/flow.H, xp_sel(2,rng)/flow.H, xp_sel(3,rng)/flow.H, 'ko', 'markerfacecolor', 'k', 'markersize', 4);
        hold on;
        quiver3sc(xp_sel(1,rng)/flow.H, xp_sel(2,rng)/flow.H, xp_sel(3,rng)/flow.H, ...
            up_sel(1,rng), up_sel(2,rng), up_sel(3,rng), scale, 'k-');
    end
    
    if showslice
        h_slice = slicen(x1vec/flow.H, x2vec/flow.H, x3vec/flow.H, u_hat, ...
            x1vec([1])/flow.H, x2vec([end])/flow.H, x3vec([end])/flow.H);
        set(h_slice, 'EdgeColor', 'none', 'FaceColor', 'interp');
    end

    box on;
    P1 = patch(x1vec([1 end end 1])/flow.H, x2vec([1 1 end end])/flow.H, x3vec([end end end end])/flow.H, 'w');
    P2 = patch(x1vec([1 1 1 1])/flow.H, x2vec([1 end end 1])/flow.H, x3vec([1 1 end end])/flow.H, 'w');
    P3 = patch(x1vec([1 end end 1])/flow.H, x2vec([end end end end])/flow.H, x3vec([1 1 end end])/flow.H, 'w');
    set([P1 P2 P3], 'EdgeColor', 'k', 'FaceColor', 'none', 'LineWidth', 2);
    
    if showcv
        plot3(ds.xp{1}(1,:)/flow.H, ds.xp{1}(2,:)/flow.H, ds.xp{1}(3,:)/flow.H, 'ro','markerfacecolor','r','markersize',4);
        plot3(ds.xp_ref{1}(1,:)/flow.H, ds.xp_ref{1}(2,:)/flow.H, ds.xp_ref{1}(3,:)/flow.H, 'ko','markerfacecolor','k','markersize',4);
        %plot3(ds.xp{1}(1,:)/flow.H, ds.xp{1}(2,:)/flow.H, ds.xp{1}(3,:)/flow.H, 'bo','markerfacecolor','b','markersize',4);
        %plot3(ds.xp_ref{1}(1,:)/flow.H, ds.xp_ref{1}(2,:)/flow.H, ds.xp_ref{1}(3,:)/flow.H, 'ro','markerfacecolor','r','markersize',4);
    end
    
    if showsurf
        c_field = Q_hat;
        c_levels= [.5];%[.2 .5]* enst_max;
        h_surf  = [];
        for n = 1 : length(c_levels)
            fv      = isosurfacend(x1m/flow.H, x2m/flow.H, x3m/flow.H, c_field, c_levels(n));
            fv_caps = isocapsnd(x1m/flow.H, x2m/flow.H, x3m/flow.H, c_field, c_levels(n));
            n_verts = size(fv.vertices,1);
            nc      = isocolorsnd(x1m/flow.H, x2m/flow.H, x3m/flow.H, u_hat, fv.vertices);
            h_surf(n) = patch(fv, 'FaceColor', [1 1 1]*.8, ...
                'EdgeColor', 'none', ...
                'FaceVertexCData', nc);
            patch(fv_caps, 'EdgeColor', 'none', 'FaceColor', [.2 .2 .2]);
        end
    end
    axis equal xy;
    xlim(x1vec([1 end])/flow.H);
    ylim([-0.5 x2vec(end)/flow.H]);
    %ylim(x2vec([1 end])/flow.H);
    zlim(x3vec([1 end])/flow.H);
    view(30,-60);
    camup([1 0 0]);
    box on;
    xl = xlabel('$y/H$', 'interpreter', 'latex', 'fontsize', font_size);
    yl = ylabel('$x/H$', 'interpreter', 'latex', 'fontsize', font_size);
    zl = zlabel('$z/H$', 'interpreter', 'latex', 'fontsize', font_size);
    %set(xl, 'Position', get(xl, 'Position')+[.25 0 0]);
    set(yl, 'Position', get(yl, 'Position')+[-.1 1.5 0]);
    set(zl, 'Position', get(zl, 'Position')+[.25 -0.25 0]);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    colormap(flip(brewermap(64,'RdBu')));
    clim([-1 1]*.8);
    %clim([0 1])
    set(gcf,'color','w');
    title(gca,vid_title,'Interpreter','latex','fontsize',40);

    % cb=colorbar;
    % title(cb,'$v/U_b$', 'interpreter', 'latex', 'fontsize', font_size);
    % set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
    % set(cb,'Location','eastoutside','ytick',-0.8:.2:.8)
    set(gca,'ytick',0:8,'xtick',-2:0.5:2,'ztick',-1:.5:0)
    
    camlight;
    lighting gouraud;

    %% capture frame
    drawnow;
    frame = getframe(gcf);
    writeVideo(vobj, frame);
end
close(vobj);
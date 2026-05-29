%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Example script to plot velocity field from data assimilation challenge
% case 1

addpath([pwd '/../../']);
addpath([pwd '/../../../misc']);
makepath;

%% input parameters
dset                = 'DA_CASE01_TR/DA_CASE01_TR_ppp_0_050/CV10-SP/epoch0/';
src_dir             = 'L:\DAChallenge\DA_CASE01_12092025\';
src_pat             = '%s/%s/s%04d-Exact.mat';
tstep_range         = 2 : 5 : 50;

font_size           = 28;
fig_offset          = 10;

%% load reconstruction
n_tstep             = length(tstep_range);
t                   = zeros(1,n_tstep);
u_t                 = cell(1,1,1,1,n_tstep);
omega_t             = cell(1,1,1,1,n_tstep);
enst_t              = cell(1,1,1,n_tstep);
for it = 1 : n_tstep
    tstep           = tstep_range(it);
    src_file            = sprintf(src_pat, src_dir, dset, tstep);
    fprintf('------------------------------------------------------------------\n');
    fprintf('loading reconstruction from %s\n', src_file);
    ds              = load(src_file);
    u_t{it}         = ds.ui_recon;
    t(it)           = ds.tstep0 * ds.dt;

    ds.omega = cat(4, ...
        ds.vgt(:,:,:,3,2)-ds.vgt(:,:,:,2,3), ...
        ds.vgt(:,:,:,1,3)-ds.vgt(:,:,:,3,1), ...
        ds.vgt(:,:,:,2,1)-ds.vgt(:,:,:,1,2));
    ds.enstrophy = sum(ds.omega.^2,4);
    omega_t{it}     = ds.omega;
    enst_t{it}      = ds.enstrophy;
end
% find mean flow and fluctuation
u_t                 = cell2mat(reshape(u_t,[1 1 1 1 n_tstep]));
enst_t              = cell2mat(enst_t);
omega_t             = cell2mat(omega_t);
omega_mean          = squeeze(mean(omega_t, [1 5]));
omega_prime         = omega_t - shiftdim(omega_mean,-1);
U_mean              = squeeze(mean(u_t, [1 5])); % ny x nz x 3
u_prime             = u_t - shiftdim(U_mean,-1); 

%% load grid
flow                = ds.flow;
domain_lim          = ds.domain_lim;

% details of the grid for reconstructed velocity field
x1vec               = ds.x1vec;
x2vec               = ds.x2vec;
x3vec               = ds.x3vec;
n_grid              = [length(x1vec) length(x2vec) length(x3vec)];
[x1m,x2m,x3m]       = ndgrid(x1vec,x2vec,x3vec);
[x2g,x3g]           = ndgrid(x2vec,x3vec);
dx                  = mean(diff(x1vec));

%% plot mean flow
figure(1);
clf;
scale=2;
ry=1:2:n_grid(2);
rz=1:2:n_grid(2);
imagesc(x2vec/flow.h, x3vec/flow.h, U_mean(:,:,1)'/flow.U_bulk);
hold on;
quiversc(x2g(ry,rz)/flow.h, x3g(ry,rz)/flow.h, U_mean(ry,rz,2), U_mean(ry,rz,3), scale, 'k');
axis equal tight xy;
cb=colorbar;
xlabel('$y/h$','interpreter','latex','fontsize',font_size);
ylabel('$z/h$','interpreter','latex','fontsize',font_size);
set(gca,'ticklabelinterpreter','latex','fontsize',font_size);

%% plot slice in xy and xz plane
figure(2);
clevel = linspace(0,10,6);

for it = 1:n_tstep
    clf;
    ww = sqrt(sum(omega_prime(:,:,end-3,:,it).^2, 4));
    contourf(x1vec/flow.h, x2vec/flow.h, ww' * flow.h/flow.U_bulk, clevel);
    hold on;
    axis equal tight xy;
    cb=colorbar;
    set(cb,'ticklabelinterpreter','latex');
    clim(clevel([1 end]));
    title(cb,'$|\omega''|h/U_b$','interpreter','latex','fontsize',font_size);
    set(gca,'xtick',0:0.1:1,'ytick',0:0.1:1);
    grid on;
    set(gca,'GridLineWidth',2,'GridAlpha',0.5)
    xlabel('$x/h$','interpreter','latex','fontsize',font_size);
    ylabel('$y/h$','interpreter','latex','fontsize',font_size);
    set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
    titstr=sprintf('$t U_b/h = %0.2f$', t(it)*flow.U_bulk/flow.h);
    title(titstr,'interpreter','latex','fontsize',font_size);
    drawnow;
    fname=sprintf('t%02d.png', round(t(it)/ds.dt));
    exportgraphics(gcf,fname,'ContentType','image');
end
return
%% loop over lags
for tlag = 0 : 9
    %% calculate correlation 
    tau                 = t(tlag+1) - t(1);
    x2range             = find(x2vec > 0.5*flow.h);
    x3range             = find(x3vec > 0.5*flow.h);
    [~,lags]            = xcorr(u_prime(:,1), u_prime(:,1));
    r                   = dx*lags;
    n_x_lag             = length(lags);
    Ruu                 = zeros(n_x_lag,3);
    n_sum               = 0;
    u_var               = squeeze(mean(u_prime(:,x2range,x3range,:,:).^2,[1 2 3 5]));
    for i1 = 1 %: (n_tstep - tlag)
        for c = 1 : 3
            u1          = u_prime(:,:,:,c,i1+tlag);
            u2          = u_prime(:,:,:,c,i1);
            for ix2 = x2range
                for ix3 = x3range
                    Ruu(:,c) = Ruu(:,c) + xcorr(u1(:,ix2,ix3), u2(:,ix2,ix3), 'unbiased');
                    n_sum = n_sum+1;
                end
            end
        end
    end
    Ruu = Ruu / n_sum;
    %Ruu                 = Ruu / (length(x2range) * length(x3range) * (n_tstep-tlag));
    U_local = mean(U_mean(x2range,x3range,1),'all');
    %% plot correlation function
    figure(2);
    if tlag == 0
        clf;
    end
    U=U_local;%flow.U_bulk;
    legstr = sprintf('$\\tau \\overline{U}/h = %0.3f$', tau*U/flow.h);
    for c = 1 
        plot(r/flow.h, Ruu(:,c), '.-', 'DisplayName', legstr);
        hold on;
    end
    xlabel('$r/h$', 'interpreter', 'latex','fontsize',font_size);
    ylabel('$\langle u(x+r,y,z,t+\tau)u(x,y,z,t) \rangle$', 'Interpreter','latex','fontsize',font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    set(legend,'interpreter','latex');
end
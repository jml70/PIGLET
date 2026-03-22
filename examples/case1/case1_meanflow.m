%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% evaluate mean flow field directly from the data for CASE01
% compare this to the mean flow field for the reference DNS
% 

mean_file   = 'L:\DAChallenge\plotyz_Retau1000.dat.txt';
src_dir     = 'L:\DAChallenge\DA_CASE01\DA_CASE01_TR\DA_CASE01_TR_ppp_0_200\CV10-TR\';
src_pat     = '%s/s%04d.mat';
dst_pat     = src_pat;

tstep_range = 2:47;%0:48;
n_bins      = 25;
font_size   = 20;

%% load mean velocity field 
fprintf('loading mean velocity from %s\n', mean_file);
[Vmean,flow] = case1_loadmean(mean_file);

%% create reference structure with details about this flow
fprintf('mean flow statistics:\n');
fprintf('U_bulk = %0.3f m/s\n', flow.U_bulk);
fprintf('u_tau  = %0.3f m/s\n', flow.u_tau);
fprintf('delta_nu=%0.3f mm\n', flow.delta_nu*1e3);
fprintf('Re_tau = %0.0f\n', flow.h/flow.delta_nu);
fprintf('epsilon= %0.3g W/kg\n', flow.epsilon);
fprintf('eta    = %0.3g mm\n', flow.eta*1e3);

%% load prototype
src_file    = sprintf(src_pat, src_dir, tstep_range(1));
fprintf('load %s\n', src_file);
fs          = load(src_file);
% size of grid elements for reconstruction
dx1         = mean(diff(fs.x1vec));
dx2         = mean(diff(fs.x2vec));
dx3         = mean(diff(fs.x3vec));
% size of bins for histogram of mean flow
x1_edges    = linspace(fs.domain_lim(1,1), fs.domain_lim(2,1), n_bins+1);
x2_edges    = linspace(fs.domain_lim(1,2), fs.domain_lim(2,2), n_bins+1);
x3_edges    = linspace(fs.domain_lim(1,3), fs.domain_lim(2,3), n_bins+1);
x2_ctrs     = 1/2*(x2_edges(1:end-1)+x2_edges(2:end));
x3_ctrs     = 1/2*(x3_edges(1:end-1)+x3_edges(2:end));
dx2_bin     = mean(diff(x2_edges));
dx3_bin     = mean(diff(x3_edges));
fprintf('grid spacing is %0.3f x %0.3f x %0.3f mm\n', [dx1 dx2 dx3]*1e3);
fprintf('bin spacing is  %0.3f x %0.3f mm\n', [dx2_bin, dx3_bin]*1e3);

%% initialise 
xi_hist     = zeros(n_bins,n_bins);
ui_hist     = zeros(n_bins,n_bins,3);
uiuj_hist   = zeros(n_bins,n_bins,3,3);
n_tstep     = length(tstep_range);
U_bulk_prt  = [0;0;0];
UU_bulk_prt = zeros(3);

%% load data
for it = 1 : n_tstep
    %% load snapshot of tracers
    src_file    = sprintf(src_pat, src_dir, tstep_range(it));
    fprintf('load %s\n', src_file);
    fs          = load(src_file);

    pos         = fs.xp{1};
    vel         = fs.up{1};
    n_particles = size(pos,2);
    % clip position
    pos         = min(fs.domain_lim(2,:)', max(fs.domain_lim(1,:)', pos));

    %% interpolate reference mean velocity on particles
    Ubar        = zeros(3,n_particles);
    for i = 1 : 3
        Ubar(i,:)= interpn(Vmean.y, Vmean.z, Vmean.U(:,:,i), pos(2,:), pos(3,:), 'spline', nan);
    end
    uprime      = vel - Ubar;
    if any(isnan(uprime(:)))
        error('NaNs? in my data? it''s more likely than you think');
    end

    %% store fluctuation
    %{
    fs.xp       = {pos};    % truncated position
    fs.up       = {vel};    % velocity
    fs.uprime   = {uprime}; % velocity fluctuation
    % mean velocity field
    fs.Uref     = Vmean.U;
    fs.x2ref    = Vmean.y;
    fs.x3ref    = Vmean.z;
    fs.flow     = flow;
    dst_file    = sprintf(dst_pat, src_dir, tstep_range(it));
    fprintf('save to %s\n', dst_file);
    %save(dst_file, '-struct', 'fs');
    %}

    %% bulk velocity estimate based on particle velocity
    U_bulk_prt  = U_bulk_prt + mean(vel,2) / n_tstep;
    UU_bulk_prt = UU_bulk_prt+ vel*vel' / (n_particles*n_tstep);

    %% binning average of mean flow field
    [x2_idx,~]  = discretize(pos(2,:), x2_edges);
    [x3_idx,~]  = discretize(pos(3,:), x3_edges);
    valid       = ~isnan(x2_idx) & ~isnan(x3_idx);
    subs        = [x2_idx(1,valid)', x3_idx(1,valid)'];
    
    xi_hist     = xi_hist + accumarray(subs, 1);
    for i = 1 : 3
        ui_hist(:,:,i)      = ui_hist(:,:,i) + accumarray(subs, vel(i,valid)', [n_bins n_bins]);
        % Reynolds stresses are calculated wrt. reference velocity field
        for j = 1 : 3
            uiuj            = uprime(i,valid) .* uprime(j,valid);
            uiuj_hist(:,:,i,j)= uiuj_hist(:,:,i,j) + accumarray(subs, uiuj(:), [n_bins n_bins]);
        end
    end
end
% mean reynolds stress, evaluated on particles
uu_bulk_prt = UU_bulk_prt - U_bulk_prt*U_bulk_prt';
ui_mean     = ui_hist ./ xi_hist;
uiuj_mean   = uiuj_hist./xi_hist;
U_bulk_hist = squeeze(mean(ui_mean, [1 2]));
uu_bulk_hist= squeeze(mean(uiuj_mean, [1 2]));
flow.U_bulk = squeeze(trapz(Vmean.y, trapz(Vmean.z, Vmean.U(:,:,1), 2), 1)) / (2*flow.h)^2;

%% report
fprintf('bulk velocity is    %0.3f %0.3f %0.3f m/s\n', U_bulk_prt);
fprintf('from histogram      %0.3f %0.3f %0.3f m/s\n', U_bulk_hist);
fprintf('bulk Reynolds stress, + units:\n');
disp(uu_bulk_prt/flow.u_tau^2);
fprintf('hist Reynolds stress, + units:\n');
disp(uu_bulk_hist/flow.u_tau^2);
fprintf('ref  Reynolds stress, + units:\n');
disp(flow.U_bulk/flow.u_tau^2);
fprintf('ref u''/u_tau: %g\n', sqrt(trace(flow.U_bulk/flow.u_tau^2)/3));

%% mean flow quiver plot
figure(1);
clf;
scale=20;
pcolor(Vmean.y/flow.h, Vmean.z/flow.h, Vmean.U(:,:,1)', 'EdgeColor', 'none');
hold on;
ry=1:8:length(Vmean.y);
rz=1:8:length(Vmean.z);
quiversc(Vmean.y(ry)/flow.h, Vmean.z(rz)/flow.h, ...
    Vmean.U(ry,rz,2)',Vmean.U(ry,rz,3)', scale, 'k')
axis equal tight xy;
xlim([0 2]);
ylim([0 2]);
xlabel('$y/h$','Interpreter','latex','FontSize',font_size);
ylabel('$z/h$','Interpreter','latex','FontSize',font_size);
set(gca,'fontsize',font_size,'ticklabelinterpreter','latex');
cb=colorbar;
title(cb, '$U$ [m/s]', 'interpreter','latex')

%% plot number density 
figure(2);
clf;
imagesc(x2_ctrs, x3_ctrs, xi_hist')
axis equal tight xy;
xlabel('$y$','Interpreter','latex','FontSize',font_size);
ylabel('$z$','Interpreter','latex','FontSize',font_size);
cb=colorbar;
title('Number Density of Particles');
set(gca,'FontSize',font_size,'TickLabelInterpreter','latex');

%% plot mean flow
figure(3);
layout = tiledlayout(2,3,'TileSpacing','compact','Padding','compact');
 
for i = 1 : 3
    %% particle mean
    nexttile(i);
    imagesc(x2_ctrs, x3_ctrs, ui_mean(:,:,i)'/flow.U_bulk)

    axis equal tight xy;
    xlabel('$y$','Interpreter','latex','FontSize',font_size);
    ylabel('$z$','Interpreter','latex','FontSize',font_size);
    cb=colorbar;
    titstr=sprintf('$\\overline{U}_{%d}$',i);
    title(titstr,'Interpreter','latex','FontSize',font_size);
    set(gca,'FontSize',font_size,'TickLabelInterpreter','latex');
    xlim([0 flow.h]);
    ylim([0 flow.h]);

    %% reference
    nexttile(i+3);
    S = pcolor(Vmean.y, Vmean.z, Vmean.U(:,:,i)'/flow.U_bulk);
    hold on;
    set(S,'EdgeColor','none');
    axis equal tight xy;
    xlabel('$y$','Interpreter','latex','FontSize',font_size);
    ylabel('$z$','Interpreter','latex','FontSize',font_size);
    cb=colorbar;
    titstr=sprintf('$\\overline{U}_{%d}$ Ref.',i);
    title(titstr,'Interpreter','latex','FontSize',font_size);
    set(gca,'FontSize',font_size,'TickLabelInterpreter','latex');
    xlim([0 flow.h]);
    ylim([0 flow.h]);
end

%% plot normal Reynolds stresses
figure(4);
clf;
layout  = tiledlayout(2,4,'TileSpacing','compact','Padding','compact');
tke_mean= 1/2*(uiuj_mean(:,:,1,1) + uiuj_mean(:,:,2,2) + uiuj_mean(:,:,3,3));
tke_ref = 1/2*(Vmean.uu(:,:,1,1) + Vmean.uu(:,:,2,2) + Vmean.uu(:,:,3,3));

plt_mean= {uiuj_mean(:,:,1,1), uiuj_mean(:,:,2,2), uiuj_mean(:,:,3,3), tke_mean};
plt_ref = { Vmean.uu(:,:,1,1),  Vmean.uu(:,:,2,2),  Vmean.uu(:,:,3,3), tke_ref};
 
for i = 1 : 4
    %% particle mean
    nexttile(i);
    imagesc(x2_ctrs, x3_ctrs, plt_mean{i}'/flow.u_tau^2)

    axis equal tight xy;
    xlabel('$y$','Interpreter','latex','FontSize',font_size);
    ylabel('$z$','Interpreter','latex','FontSize',font_size);
    cb=colorbar;
    titstr=sprintf('$\\overline{u_%du_%d}$', i, i);
    title(titstr,'Interpreter','latex','FontSize',font_size);
    set(gca,'FontSize',font_size,'TickLabelInterpreter','latex');
    xlim([0 flow.h]);
    ylim([0 flow.h]);

    %% reference
    nexttile(i+4);
    S = pcolor(Vmean.y, Vmean.z, plt_ref{i}'/flow.u_tau^2);
    set(S,'EdgeColor','none');
    axis equal tight xy;
    xlabel('$y$','Interpreter','latex','FontSize',font_size);
    ylabel('$z$','Interpreter','latex','FontSize',font_size);
    cb=colorbar;
    titstr=sprintf('$\\overline{u_%du_%d}$ Ref.', i, i);
    title(titstr,'Interpreter','latex','FontSize',font_size);
    set(gca,'FontSize',font_size,'TickLabelInterpreter','latex');
    xlim([0 flow.h]);
    ylim([0 flow.h]);
end

%% plot quiver
figure(1);
clf;
quiver3(pos(1,:), pos(2,:), pos(3,:), vel(1,:), vel(2,:), vel(3,:));
axis equal tight xy;

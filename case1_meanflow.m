%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% evaluate mean flow field directly from the data for CASE01
% compare this to the mean flow field for the reference DNS
% 

mean_file   = 'L:\DAChallenge\plotyz_Retau1000.dat.txt';
src_dir     = 'L:\DAChallenge\DA_CASE01\DA_CASE01_TR\DA_CASE01_TR_ppp_0_010';
src_pat     = '%s/s%04d-cv50.mat';
dst_pat     = src_pat;

tstep_range = 0:48;
n_bins      = 25;
h           = 0.1; % half height, m
U_bulk_ref  = 0.2; % bulk velocity, reference value, m/s
nu          = 1e-6; % kinematic viscosity of liquid
rho         = 1000; % density, kg/m^3
font_size   = 20;

%% load mean velocity field 
fprintf('loading mean velocity from %s\n', mean_file);
rawdata     = readmatrix(mean_file, 'NumHeaderLines', 20);
n_ref       = size(rawdata,1);
x3ref       = (1+rawdata(:,1)) * h; % z coordinate
x2ref       = (1+rawdata(:,2)) * h; % y coordinate
U1ref       = rawdata(:,3) * U_bulk_ref; % mean streamwise velocity
U2ref       = rawdata(:,5) * U_bulk_ref; % 
U3ref       = rawdata(:,6) * U_bulk_ref;
Uiref       = cat(2, U1ref, U2ref, U3ref);% all components of mean flow, as field
U1ref_utau  = rawdata(:,4);
% get friction velocity 
p_utau      = polyfit(U1ref_utau, U1ref, 1);
u_tau_ref   = p_utau(1);
delta_nu_ref= nu/u_tau_ref;
% get reynolds stress
uiuj_ref    = zeros(n_ref,3,3);
uiuj_ref(:,1,1) = rawdata(:,7) * u_tau_ref^2; % uu
uiuj_ref(:,2,2) = rawdata(:,8) * u_tau_ref^2; % vv
uiuj_ref(:,3,3) = rawdata(:,9) * u_tau_ref^2; % ww
uiuj_ref(:,1,2) = rawdata(:,10) * u_tau_ref^2; % uv
uiuj_ref(:,2,1) = rawdata(:,10) * u_tau_ref^2; % uv
uiuj_ref(:,1,3) = rawdata(:,11) * u_tau_ref^2; % uw
uiuj_ref(:,3,1) = rawdata(:,11) * u_tau_ref^2; % uw
uiuj_ref(:,2,3) = rawdata(:,12) * u_tau_ref^2; % uw
uiuj_ref(:,3,2) = rawdata(:,12) * u_tau_ref^2; % uw
% reshape, these are ordered so that x2 is increasing along first dimension
% x3 is increasing along second dimension
sz_ref      = [256 256];
x2ref       = reshape(x2ref, sz_ref);
x3ref       = reshape(x3ref, sz_ref);
x2ref       = x2ref(:,1)';
x3ref       = x3ref(1,:);
Ui_ref      = reshape(Uiref, [sz_ref 3]);
uiuj_ref    = reshape(uiuj_ref, [sz_ref 3 3]);
% pad with boundary condition
Ui_ref      = cat(1, 0*Ui_ref(1,:,:), Ui_ref([1:end end],:,:));
Ui_ref      = cat(2, 0*Ui_ref(:,1,:), Ui_ref(:,[1:end end],:));
x2ref       = [0 x2ref h];
x3ref       = [0 x3ref h];

%% create reference structure with details about this flow
flow        = struct();
flow.h      = h;
flow.U_bulk = U_bulk_ref;
flow.u_tau  = u_tau_ref;
flow.nu     = nu;
flow.delta_nu= delta_nu_ref;
flow.epsilon= 2*U_bulk_ref*u_tau_ref^2/h;
flow.eta    = (nu^3/flow.epsilon)^(1/4);

fprintf('mean flow statistics:\n');
fprintf('U_bulk = %0.3f m/s\n', U_bulk_ref);
fprintf('u_tau  = %0.3f m/s\n', u_tau_ref);
fprintf('delta_nu=%0.3f mm\n', delta_nu_ref*1e3);
fprintf('Re_tau = %0.0f\n', h/delta_nu_ref);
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
        Ubar(i,:)= interpn(x2ref, x3ref, Ui_ref(:,:,i), pos(2,:), pos(3,:), 'spline', nan);
    end
    uprime      = vel - Ubar;
    if any(isnan(uprime(:)))
        error('NaNs? in my data? it''s more likely than you think');
    end

    %% store fluctuation
    fs.xp       = {pos};    % truncated position
    fs.up       = {vel};    % velocity
    fs.uprime   = {uprime}; % velocity fluctuation
    % mean velocity field
    fs.Uref     = Ui_ref;
    fs.x2ref    = x2ref;
    fs.x3ref    = x3ref;
    fs.flow     = flow;
    dst_file    = sprintf(dst_pat, src_dir, tstep_range(it));
    fprintf('save to %s\n', dst_file);
    save(dst_file, '-struct', 'fs');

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
uu_bulk_ref = squeeze(trapz(x2ref(2:end-1), trapz(x3ref(2:end-1), uiuj_ref, 2), 1)) / h^2;

%% report
fprintf('bulk velocity is    %0.3f %0.3f %0.3f m/s\n', U_bulk_prt);
fprintf('from histogram      %0.3f %0.3f %0.3f m/s\n', U_bulk_hist);
fprintf('bulk Reynolds stress, + units:\n');
disp(uu_bulk_prt/u_tau_ref^2);
fprintf('hist Reynolds stress, + units:\n');
disp(uu_bulk_hist/u_tau_ref^2);
fprintf('ref  Reynolds stress, + units:\n');
disp(uu_bulk_ref/u_tau_ref^2);
fprintf('ref u''/u_tau: %g\n', sqrt(trace(uu_bulk_ref/u_tau_ref^2)/3));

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
    imagesc(x2_ctrs, x3_ctrs, ui_mean(:,:,i)'/U_bulk_ref)

    axis equal tight xy;
    xlabel('$y$','Interpreter','latex','FontSize',font_size);
    ylabel('$z$','Interpreter','latex','FontSize',font_size);
    cb=colorbar;
    titstr=sprintf('$\\overline{U}_{%d}$',i);
    title(titstr,'Interpreter','latex','FontSize',font_size);
    set(gca,'FontSize',font_size,'TickLabelInterpreter','latex');
    xlim([0 h]);
    ylim([0 h]);

    %% reference
    nexttile(i+3);
    S = pcolor(x2ref, x3ref, Ui_ref(:,:,i)'/U_bulk_ref);
    set(S,'EdgeColor','none');
    axis equal tight xy;
    xlabel('$y$','Interpreter','latex','FontSize',font_size);
    ylabel('$z$','Interpreter','latex','FontSize',font_size);
    cb=colorbar;
    titstr=sprintf('$\\overline{U}_{%d}$ Ref.',i);
    title(titstr,'Interpreter','latex','FontSize',font_size);
    set(gca,'FontSize',font_size,'TickLabelInterpreter','latex');
    xlim([0 h]);
    ylim([0 h]);
end

%% plot normal Reynolds stresses
figure(4);
clf;
layout  = tiledlayout(2,4,'TileSpacing','compact','Padding','compact');
tke_mean= 1/2*(uiuj_mean(:,:,1,1) + uiuj_mean(:,:,2,2) + uiuj_mean(:,:,3,3));
tke_ref = 1/2*(uiuj_ref(:,:,1,1) + uiuj_ref(:,:,2,2) + uiuj_ref(:,:,3,3));

plt_mean= {uiuj_mean(:,:,1,1), uiuj_mean(:,:,2,2), uiuj_mean(:,:,3,3), tke_mean};
plt_ref = { uiuj_ref(:,:,1,1),  uiuj_ref(:,:,2,2),  uiuj_ref(:,:,3,3), tke_ref};
 
for i = 1 : 4
    %% particle mean
    nexttile(i);
    imagesc(x2_ctrs, x3_ctrs, plt_mean{i}'/u_tau_ref^2)

    axis equal tight xy;
    xlabel('$y$','Interpreter','latex','FontSize',font_size);
    ylabel('$z$','Interpreter','latex','FontSize',font_size);
    cb=colorbar;
    titstr=sprintf('$\\overline{u_%du_%d}$', i, i);
    title(titstr,'Interpreter','latex','FontSize',font_size);
    set(gca,'FontSize',font_size,'TickLabelInterpreter','latex');
    xlim([0 h]);
    ylim([0 h]);

    %% reference
    nexttile(i+4);
    S = pcolor(x2ref(2:end-1), x3ref(2:end-1), plt_ref{i}'/u_tau_ref^2);
    set(S,'EdgeColor','none');
    axis equal tight xy;
    xlabel('$y$','Interpreter','latex','FontSize',font_size);
    ylabel('$z$','Interpreter','latex','FontSize',font_size);
    cb=colorbar;
    titstr=sprintf('$\\overline{u_%du_%d}$ Ref.', i, i);
    title(titstr,'Interpreter','latex','FontSize',font_size);
    set(gca,'FontSize',font_size,'TickLabelInterpreter','latex');
    xlim([0 h]);
    ylim([0 h]);
end

%% plot quiver
figure(1);
clf;
quiver3(pos(1,:), pos(2,:), pos(3,:), vel(1,:), vel(2,:), vel(3,:));
axis equal tight xy;

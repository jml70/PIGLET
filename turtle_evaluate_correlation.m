%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% evaluate two point correlation model
addpath(genpath([fileparts(mfilename('fullpath')) '/core']));

%% input parameters
sim_dir             = 'L:\turtle\p512';
sim_name            = 'p512';
sim_pat             = '%s/%s.h5';
%correl_pat          = '%s/downsample32x/noise1/TwoPointSingleTimeCorrelationSpectral_t016352_r3.mat';
correl_pat          = '%s/downsample32x/noise0/TwoPointTwoTimeCorrelationSpectral_acc_t008160.mat';

% downsample32x / noise0 / [5e1 1e1] / [3.5e0 1e1] / 17e1
% downsample8x  / noise0 / [8e1 1e1] / [5.0e0 1e1] / 45e1
% downsample2x  / noise0 / [1.9e1 1e1]/[1.5e1 1e1] / 70e1
% downsample32x / noise1 / [6.15e1 1e1] / xx / 1e2
% downsample8x  / noise1 / [8e1 1e1]    / xx / 6e2
% downsample2x  / noise1 / [1.9e1 1e1]  / xx / 21e2

lambdaR             = [10e1 10e1];%7.3e1 3e-1];%3e-2;%15e-3;  % regularisation parameter
posdef              = true; % enforce positive definite condition?
skewsym             = false; % is auxililiary field skew symmetric?
usewindow           = false;

font_size           = 24;

%% load hdf5 with statistics
sim_file            = sprintf(sim_pat, sim_dir, sim_name);
fprintf('loading simulation information from %s\n', sim_file);
flow                = turtle_parameters(sim_file);
nu                  = flow.parameters.nu;
tau_eta_ref         = 1/sqrt(flow.moments.enstrophy(512));
eta_ref             = sqrt(nu*tau_eta_ref);
flow.epsilon        = flow.nu/flow.tau_eta^2;

%% load
correl_file         = sprintf(correl_pat, sim_dir);
fprintf('loading %s\n', correl_file);
fs                  = load(correl_file);
correlation         = fs.correlation;
delta_iter          = fs.delta_iter;
n_delta             = length(delta_iter);
k0                  = find(delta_iter==0);
rvec                = correlation.rvec;
box_size            = 64*diff(rvec(1:2));%rvec(end)/sqrt(3);
fprintf('done\n');

fprintf('previous lambda: %g %g\n', correlation.lambda);

%% reconstruction grid
rvec                = correlation.rvec;
x1vec               = rvec(rvec<box_size);
x1vec               = [-x1vec(end:-1:2), x1vec];
x2vec               = x1vec;
x3vec               = x1vec;
[x1m,x2m,x3m]       = ndgrid(x1vec, x2vec, x3vec);
ximat               = [x1m(:) x2m(:) x3m(:)]';
n_grid              = size(x1m);
dx1                 = mean(diff(x1vec));
dx2                 = mean(diff(x2vec));
dx3                 = mean(diff(x3vec));

%% fit correlation functions
correlation.fit(lambdaR, posdef, skewsym);
% optionally apply window
if usewindow
    correlation.window(@wendland, correlation.rvec(end));
end

%% evaluate correlation functions
% typical velocity 
u_prime     = sqrt(correlation.u_var);
a_prime     = sqrt(correlation.a_var);
lag0        = find(correlation.lags==0);

% velocity-velocity correlation
[RLL_uu, RNN_uu]  = correlation.correlation(correlation.rvec);
[RLL1_uu, RNN1_uu]= correlation.correlation(correlation.rvec, 1);
[RLL2_uu, RNN2_uu]= correlation.correlation(correlation.rvec, 2);
DLL_uu = 2*(u_prime^2 - RLL_uu);
DNN_uu = 2*(u_prime^2 - RNN_uu);

% acceleration correlation
[RLL_aa, RNN_aa] = correlation.correlation(correlation.rvec, 0, [], [], 'AA');
DLL_aa = 2*(a_prime^2 - RLL_aa);
DNN_aa = 2*(a_prime^2 - RNN_aa);

% velocity-acceleration correlation
[RLL_au, RNN_au, RSS_au] = correlation.correlation(correlation.rvec, 0, [], [], 'AU');
DLL_au = 2*(correlation.au_var*0-RLL_au);
DNN_au = 2*(correlation.au_var*0-RNN_au);
DSS_au = 2*(correlation.au_var*0-RSS_au);

% variance
RLL_uu0 = RLL_uu(1,lag0);
RLL_aa0 = RLL_aa(1,lag0);

%% create block correlation matrix for longitudinal component
n_t         = length(correlation.tau);
n_r         = length(rvec);
Ruu_mat     = cell(1, n_t, 1, n_t);
Raa_mat     = cell(1, n_t, 1, n_t);
Rau_mat     = cell(1, n_t, 1, n_t);

for t1 = 1 : n_t
    for t2 = 1 : n_t
        Ruu_mat{1,t1,1,t2} = correlation.covarianceTensor([1;0;0]*rvec, [1;0;0]*rvec, t1, t2, zeros(1,6), 'UU');
        Raa_mat{1,t1,1,t2} = correlation.covarianceTensor([1;0;0]*rvec, [1;0;0]*rvec, t1, t2, zeros(1,6), 'AA');
        Rau_mat{1,t1,1,t2} = correlation.covarianceTensor([1;0;0]*rvec, [1;0;0]*rvec, t1, t2, zeros(1,6), 'AU');
    end
end
Ruu_mat = reshape(cell2mat(Ruu_mat), 3*n_t*n_r, 3*n_t*n_r);
Raa_mat = reshape(cell2mat(Raa_mat), 3*n_t*n_r, 3*n_t*n_r);
Rau_mat = reshape(cell2mat(Rau_mat), 3*n_t*n_r, 3*n_t*n_r);
RNNmat  = [Ruu_mat, Rau_mat'; Rau_mat, Raa_mat];

[Phi,lamAU]   = eig(RNNmat);
lamAU       = diag(lamAU);
lamUU       = eig(Ruu_mat);
lamAA       = eig(Raa_mat);

fprintf('Velocity correlation:\n');
fprintf('   maximum eigenvalue: %g\n', max(lamUU));
fprintf('   minimum eigenvalue: %g\n', min(lamUU));
fprintf('   # eigenvalues < 0 : %d / %d\n', nnz(lamUU<0), numel(lamUU));

fprintf('Acceleration correlation:\n');
fprintf('   maximum eigenvalue: %g\n', max(lamAA));
fprintf('   minimum eigenvalue: %g\n', min(lamAA));
fprintf('   # eigenvalues < 0 : %d / %d\n', nnz(lamAA<0), numel(lamAA));

fprintf('Velocity-Acceleration correlation:\n')
fprintf('   maximum eigenvalue: %g\n', max(lamAU));
fprintf('   minimum eigenvalue: %g\n', min(lamAU));
fprintf('   # eigenvalues < 0 : %d / %d\n', nnz(lamAU<0), numel(lamAU));

%% evaluate dissipation from fit
% evaluate mean square gradient from correlation function
[dRLL2_0,dRNN2_0] = correlation.correlation(0, 2);
du1dx1_sq   = -dRLL2_0(correlation.lags==0);
epsilon     = 15*nu*du1dx1_sq;
tau_eta     = sqrt(nu/epsilon);

%% report measurement noise
u_noise_var = correlation.u_var - RLL_uu0;
a_noise_var = correlation.a_var - RLL_aa0;
fprintf('<u^2> (direct): %g\n', correlation.u_var);
fprintf('RLL(0)        : %g\n', RLL_uu0);
fprintf('noise         : %g\n', u_noise_var);
fprintf('SNR           : %0.1f dB\n', -10*log10(u_noise_var/correlation.u_var));
fprintf('\n');
fprintf('<a^2> (direct): %g\n', correlation.a_var);
fprintf('RLL(0)        : %g\n', RLL_aa0);
fprintf('noise         : %g\n', a_noise_var);
fprintf('SNR           : %0.1f dB\n', -10*log10(a_noise_var/correlation.a_var));
fprintf('\n')
fprintf('tau_eta       : %g\n', tau_eta);
fprintf('tau_eta_ref   : %g\n', tau_eta_ref);

%% save
fs.correlation      = correlation;
fprintf('saving to %s\n', correl_file);
save(correl_file, '-v7.3', '-struct', 'fs');
%warning('NOT SAVED')

%% plot correlation functions
figure(3);
clf;
ip0= correlation.pairmap(k0, k0);

for ip = 1 : correlation.n_covar
    % longitudinal correlation function
    legstr = sprintf('$\\tau^\\star=%+0.2f$', correlation.lags(ip)/tau_eta_ref);
    subplot(1,2,1);
    hold on;
    plot(rvec/eta_ref, RLL_uu(:, ip)/RLL_uu0, '+-', 'DisplayName', legstr);
    set(gca, 'ColorOrderIndex', get(gca,'ColorOrderIndex')-1);
    plot(rvec/eta_ref, RLL1_uu(:, ip), '.-', 'HandleVisibility', 'off');
   
    % transverse correlation function
    subplot(1,2,2);
    hold on;
    plot(rvec/eta_ref, RNN_uu(:, ip)/RLL_uu0, '+-', 'DisplayName', legstr);
    set(gca, 'ColorOrderIndex', get(gca,'ColorOrderIndex')-1);
    plot(rvec/eta_ref, RNN1_uu(:, ip), '.-', 'HandleVisibility', 'off');
end
ystr = {'$R_{LL}$', '$R_{NN}$'};
for s = 1 :2
    % longitudinal 
    subplot(1,2,s);             
    xlabel('$r/\eta$', 'interpreter', 'latex', 'fontsize', font_size);
    ylabel(ystr{s}, 'interpreter', 'latex', 'fontsize', font_size);
    set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
    pbaspect([4/3 1 1]);
    ylim([-1 1]);
    xlim(rvec([1 end])/eta_ref);
    plot([box_size box_size]/eta_ref, [-1 1], 'k--','handlevisibility','off');
    box on;

end
set(legend,'interpreter','latex','fontsize',font_size,'location','southeast','numcolumns',2);
set(gcf,'color','w');


%% plot acceleration-acceleration correlation
figure(4);
clf;
for ip = 1 : correlation.n_covar
    % longitudinal correlation function
    legstr = sprintf('$\\tau^\\star=%+0.2f$', correlation.lags(ip)/tau_eta_ref);
    subplot(1,2,1);
    hold on;
    plot(rvec/flow.eta, RLL_aa(:, ip)/a_prime^2, '+-', 'DisplayName', legstr);
    
    % transverse correlation function
    subplot(1,2,2);
    hold on;
    plot(rvec/flow.eta, RNN_aa(:, ip)/a_prime^2, '+-', 'DisplayName', legstr);
end
ystr = {'$R_{LL}^{aa}$', '$R_{NN}^{aa}$'};
for s = 1 :2
    % longitudinal 
    subplot(1,2,s);             
    xlabel('$r/\eta$', 'interpreter', 'latex', 'fontsize', font_size);
    ylabel(ystr{s}, 'interpreter', 'latex', 'fontsize', font_size);
    set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
    pbaspect([4/3 1 1]);
    ylim([-1 1]);
    xlim(rvec([1 end])/flow.eta);
    plot([box_size box_size]/flow.eta, [-1 1], 'k--','handlevisibility','off');
    axis tight;
end
set(legend,'interpreter','latex','fontsize',font_size,'location','south','numcolumns',2);

%% plot velocity-acceleration correlation
figure(5);
clf;
for ip = 1 : correlation.n_covar
    hold on;
    legstr = sprintf('${\\tau}^\\star=%+0.2f$', (correlation.lags(ip))/tau_eta_ref);
        
    plot(rvec, RSS_au(:, ip)/a_prime/u_prime, 'x-', 'DisplayName', legstr);
    hold on;
    plot(rvec, RLL_au(:, ip)/a_prime/u_prime, '.-', 'DisplayName', legstr);
    plot(rvec, RNN_au(:, ip)/a_prime/u_prime, '+-', 'DisplayName', legstr);
end
plot(rvec([1 end]), 1/2*flow.epsilon/a_prime/u_prime*[1 1], 'k--', 'HandleVisibility','off')
xlabel('$r$', 'interpreter', 'latex', 'fontsize', font_size);
%ylabel('$R_{SS}^{au}$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$R_{LL}^{au}$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
pbaspect([4/3 1 1]);
ylim([-1 1]*.2);
xlim(rvec([1 end]));
plot([box_size box_size], [-1 1], 'k--','handlevisibility','off');

set(legend,'interpreter','latex','fontsize',font_size,'location','northeast');


%% plot velocity acceleration structure function
figure(6);
clf;
for ip = 1 : correlation.n_covar
    hold on;
    legstr = sprintf('${\\tau}^\\star=%+0.2f$', (correlation.lags(ip))/tau_eta_ref);
        
    plot(rvec, DSS_au(:, ip)./sqrt(DNN_uu(:,ip) .* DNN_aa(:,ip)), 'x-', 'DisplayName', legstr);
    plot(rvec, DLL_au(:, ip)./sqrt(DLL_aa(:,ip) .* DLL_uu(:,ip)), '.-', 'DisplayName', legstr);
    plot(rvec, DNN_au(:, ip)./sqrt(DNN_aa(:,ip) .* DNN_uu(:,ip)), '+-', 'DisplayName', legstr);
end
xlabel('$r$', 'interpreter', 'latex', 'fontsize', font_size);
ylabel('$\langle \delta u_2 \delta a_3 \rangle / \sqrt{\langle \delta u_2^2 \rangle \langle \delta a_2^2\rangle}$', 'interpreter', 'latex', 'fontsize', font_size);
set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
pbaspect([4/3 1 1]);
ylim([-1 1]);
xlim(rvec([1 end]));
plot([box_size box_size], [-1 1], 'k--','handlevisibility','off');

set(legend,'interpreter','latex','fontsize',font_size,'location','northeast');
return;

%% plot correlation function implicitly
figure(7);
clf;
fvec = linspace(-1,1);
hold on;
plot(fvec, -1/2*ones(size(fvec)), 'k-', 'linewidth', 2);
plot(fvec, 2*fvec-1, 'r-', 'linewidth', 2);
plot(fvec, 2-fvec, 'g-', 'linewidth', 2);
plot(fvec, 1/3*(2+fvec), 'b-', 'linewidth', 2);
plot(fvec, 1/6*(3 - fvec - sqrt(-23*fvec.^2+6*fvec+33)), 'm-', 'linewidth', 2);
plot(fvec, -1/3 - 2/3*fvec, 'm--', 'linewidth', 2);

plot(RLL_uu/u_prime^2, RNN_uu/u_prime^2, 'k.-');
plot(RLL_aa/a_prime^2, RNN_aa/a_prime^2, 'g.-');

xlabel('$R_{LL}$','interpreter','latex','fontsize',font_size);
ylabel('$R_{NN}$','interpreter','latex','fontsize',font_size);
set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
axis equal tight xy;
xlim([-1 1]);
ylim([-1 1]);

return;

%% evaluate LSE
x0          = [mean(x1vec);mean(x2vec);mean(x3vec)];
u0          = [0;0;0];
w0          = [1;0;0];
ui_LSE      = correlation.interpolate(ximat, {x0}, {u0}, {w0}, 1, 2);
ui_LSE      = reshape(ui_LSE, [3 n_grid]);
ui_LSE      = permute(ui_LSE, [2 3 4 1]);

omega_LSE   = curln(ui_LSE, dx1, dx2, dx3);

V               = struct('winCtrsX', x1vec, 'winCtrsY', x2vec, 'winCtrsZ', x3vec, ...
    'ux', ui_LSE(:,:,:,1), 'uy', ui_LSE(:,:,:,2), 'uz', ui_LSE(:,:,:,3));
V               = gradient_fun(V, @gradient_o2, {'QA', 'QW'});

%% plot conditional structure in 2D
figure(8);
clf;
scale=1;
rx=32;%1:2:n_grid(1);
ry=1:1:n_grid(2);
rz=1:1:n_grid(3);

imagesc(x2vec, x3vec, squeeze(omega_LSE(rx,:,:,1))');
hold on;
plot(0,0,'ko','markerfacecolor','k');

quiver(x2m(rx,ry,rz), x3m(rx,ry,rz), ...
    ui_LSE(rx,ry,rz,2), ui_LSE(rx,ry,rz,3), scale, 'k');
startx=x2vec(ry);
starty=startx;
%streamline(x2vec(ry), x3vec(rz), ...
%        squeeze(ui_LSE(rx,ry,rz,2)), squeeze(ui_LSE(rx,ry,rz,3)), ...
%        startx, starty);
axis equal tight xy;
xlim(x2vec([1 end]));
ylim(x3vec([1 end]));

cb=colorbar;
caxis([-1 1]*.02);
colormap redblue;

xlabel('$x$','interpreter','latex','fontsize',font_size);
ylabel('$y$','interpreter','latex','fontsize',font_size);
title(cb,'$\omega_z$','interpreter','latex','fontsize',font_size);
set([cb, gca],'TickLabelInterpreter','latex','fontsize',font_size);

%% plot conditional structure
figure(9);
clf;
scale=1;
rx=4:4:n_grid(1);
ry=4:4:n_grid(2);
rz=4:4:n_grid(3);
plot3(0,0,0,'ko','markerfacecolor','k');
hold on;
quiver3(x1m(rx,ry,rz), x2m(rx,ry,rz), x3m(rx,ry,rz), ...
    ui_LSE(rx,ry,rz,1), ui_LSE(rx,ry,rz,2), ui_LSE(rx,ry,rz,3), scale, 'k');

enst_hat  = V.QW * tau_eta^2;
u_hat     = ui_LSE(:,:,:,3);
enst_max  = max(enst_hat, [], 'all');  
enst_levels= [3e-3];%[.1] * enst_max;
h_surf  = [];
for n = 1 : length(enst_levels)
    fv      = isosurfacend(x1m, x2m, x3m, enst_hat, enst_levels(n));
    fv_caps = isocapsnd(x1m, x2m, x3m, enst_hat, enst_levels(n));
    n_verts =size(fv.vertices,1);
    nc  = isocolorsnd(x1m, x2m, x3m, u_hat, fv.vertices);
    h_surf(n) = patch(fv, 'FaceColor', 'interp', ...
        'EdgeColor', 'none', ...
        'FaceVertexCData', nc);
    patch(fv_caps, 'EdgeColor', 'none', 'FaceColor', [.2 .2 .2]);
end


axis equal tight xy;
xlabel('$x$','interpreter','latex','fontsize',font_size);
ylabel('$y$','interpreter','latex','fontsize',font_size);
zlabel('$z$','interpreter','latex','fontsize',font_size);
set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
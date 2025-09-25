%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% evaluate the streamwise velocity spectrum for Channel Flow correlation
% model
addpath([pwd '/../shenfun'])
addpath(genpath([fileparts(mfilename('fullpath')) '/core']));

%% input parameters
src_dir         = 'L:\shenfun\Re180\';
simname         = 'Re180_128_192_192';

dset_id         = 3;
dset_name       = { '$\ell_p = 19\delta_\nu$';
                    '$\ell_p = 12\delta_\nu$';
                    '$\ell_p = 7.7\delta_\nu$'};
src_model_path  = { [src_dir '/downsample32x/noise1/360u/epoch5/GPModel.mat'];
                    [src_dir '/downsample8x/noise1/360u/epoch5/GPModel.mat'];
                    [src_dir '/downsample2x/noise1/360u/epoch5/GPModel.mat']};
cmap            = brewermap(5,'Dark2');

marker_colour   = cmap(dset_id,:);
dset_name       = dset_name{dset_id};
src_model_path  = src_model_path{dset_id};
%src_model_path  = [src_dir '/downsample32x/noise1/360/reference/GPModel500.mat'];
eulerian_pat    = '%s/%s_correlation_lag000000.mat';

font_size       = 20;
fig_offset      = 10*dset_id;
    
b_plot_profile  = 0;
b_plot_autocorrelation=0;
b_plot_premultiplied=0;
b_plot_PSD      = 1;
b_plot_transfer = 1;
b_plot_Ruu      = 0;

%% start pool
pool            = gcp('nocreate');
if isempty(pool)
    pool        = parpool('Threads');
end

%% get simulation information from particle file
sim_file        = sprintf('%s/%s.h5', src_dir, simname);
fprintf('loading simulation from %s\n', sim_file);
info            = shenfun_read_parameters(sim_file);
flow            = info.flow;

%% load Eulerian two-point correlation
euler_file      = sprintf(eulerian_pat, src_dir, simname);
fprintf('loading correlation from %s\n', euler_file);
if exist('euler','var') == 0
    euler           = load(euler_file);
end

%% extract spectra from reference
H               = euler.domain(1);
L               = euler.domain(2);
W               = euler.domain(3);

x1ref           = euler.x1mesh;
r2ref           = euler.x2mesh;
simsize         = euler.simsize;
yplus_ref       = (x1ref+flow.h)/flow.delta_nu;
% wavenumber and spectral resolution of reference data in x2 direction
k2ref           = [0:simsize(2)/2-1, -simsize(2)/2:-1] * 2*pi/L;
dk2_ref         = k2ref(2);

Ruu_ref         = zeros(simsize(1), simsize(2));
u_var_ref       = zeros(3,simsize(1));
uiuj_ref        = zeros(simsize(1),3,3);
for ix1 = 1 : simsize(1)
    Ruu_ref(ix1,:)= euler.Rij_mean(ix1,ix1,:,euler.x3vec==0,2,2);
    for i = 1 : 3
        u_var_ref(i,ix1)= euler.Rij_mean(ix1,ix1,euler.x2vec==0,euler.x3vec==0,i,i);
        for j = 1 : 3
            uiuj_ref(ix1,i,j) = euler.Rij_mean(ix1,ix1,euler.x2vec==0,euler.x3vec==0,i,j);
        end
    end
end
Ruu_ref         = 1/2*(Ruu_ref+flip(Ruu_ref,1));
u_var_ref       = 1/2*(u_var_ref+flip(u_var_ref,2));

%% load ChannelFlowCorrelation object
fprintf('loading %s\n', src_model_path);
src_model       = load(src_model_path);
src_model       = src_model.correlation;

%% get parameters of model
n_basis         = src_model.n_basis(1);
n_k2            = src_model.n_k2;
n_k3            = src_model.n_k3;
k2vec           = src_model.k2vec;
k3vec           = src_model.k3vec;

x1vec           = src_model.x1vec;
r2vec           = (src_model.r2vec);
n_x1            = length(x1vec);
yplus           = (x1vec+flow.h)/flow.delta_nu;
dk2             = diff(k2vec(1:2));
n_p_mean        = src_model.n_train_noise / src_model.n_train_hyper;
rho_p_mean      = n_p_mean/prod(src_model.domain);
k_seeding       = 1/rho_p_mean.^(-1/3);

%% evaluate velocity variance
u_var_profile   = src_model.variance([1;0;0]*x1vec);
noise_variance  = src_model.noiseVariance;

%% interpolate two-point correlation from reference on same grid as model
[x1m,r2m]       = ndgrid(x1vec, r2vec);
Ruu_x1x2_ref    = interpn(x1ref, r2ref-2*pi, Ruu_ref, x1m, abs(r2m), 'spline', 0);

%% evaluate correlation in x1-x2 plane
fprintf('evaluating correlation...\n');
Ruu_x1x2        = zeros(n_x1, n_k2);
uiuj_singlepoint= src_model.reynoldsStress([1;0;0]*x1vec);
uiuj_profile    = zeros(n_x1, 3, 3);
for ix1 = 1 : n_x1
    Rij         = src_model.covarianceTensor(...
                    [x1vec(ix1)*ones(1,n_k2);-r2vec;zeros(1,n_k2)], ...
                    [x1vec(ix1);0;0], ...
                    1, 1, 'Exact', true);
    uiuj_profile(ix1,:,:)= shiftdim(squeeze(Rij(:,r2vec==0,:)), -1);
    Ruu_x1x2(ix1,:)=Rij(2,:,2,1);% streamwise component is 2
end

%% evaluate single point variance from training data
Rij_train_phys  = ifft(ifft(src_model.Rij_train_four  / src_model.n_train_hyper,[],6),[],5,'symmetric');
% compensate for bias in density of training data
% this means Rij_train_four is no longer positive definite
Rij_train_phys  = Rij_train_phys ./ reshape(src_model.rho_train_x2, [1 1 1 1 src_model.n_k2 1]);
Rij_train_phys  = Rij_train_phys ./ reshape(src_model.rho_train_x3, [1 1 1 1 1 src_model.n_k3]);
uiuj_train      = zeros(n_x1,3,3);
for ix1 = 1 : n_x1
    uiuj_train(ix1,:,:) = squeeze(Rij_train_phys(ix1,:,ix1,:,1,1));
end

%% find power spectral density from autocorrelation
Suu_x1x2        = fft(ifftshift(Ruu_x1x2,2), [], 2);

Suu_ref         = fft(ifftshift(Ruu_ref,2),[],2);
% check imag part is zero
disp([norm(imag(Suu_x1x2),'fro') norm(imag(Suu_ref),'fro')]);
Suu_x1x2        = real(Suu_x1x2);
Suu_ref         = real(Suu_ref);
% construct wavelength vector
lambda_x2       = 2*pi ./ k2vec;
lambda_x2_ref   = 2*pi ./ k2ref;

% adjust the normalisation of the spectrum so that the integral over
% wavenumber matches
Suu_x1x2        = Suu_x1x2 / (n_k2*dk2);
u_var_Suu       = dk2 * sum(Suu_x1x2, 2);
Suu_noise_floor = 1e-4 * ones(n_k2,1)/ (n_k2*dk2);

Suu_ref         = Suu_ref / (simsize(2)*dk2_ref);
u_var_Suu_ref   = dk2_ref * sum(Suu_ref, 2);

% premultiply spectra and normalise
Suu_x1x2_premult= Suu_x1x2 .* k2vec / flow.u_tau^2;
Suu_ref_premult = Suu_ref .* k2ref / flow.u_tau^2;

% interpolate reference spectrum
%Suu_x1x2_ref    = fft(ifftshift(Ruu_x1x2_ref,2), [], 2);
%Suu_x1x2_ref    = abs(real(Suu_x1x2_ref));% magnitude  because of truncation error
%Suu_x1x2_ref    = Suu_x1x2_ref/(n_k2*dk2);
[x1m,k2m]       = ndgrid(x1vec,k2vec);
Suu_x1x2_ref    = interpn(x1ref, fftshift(k2ref), fftshift(Suu_ref,2), x1m, k2m, 'spline', nan);

%% plot variance
if b_plot_profile
    figure(fig_offset+3);
    clf;
    cmap        = brewermap(6,'Dark2');
    cmap(4,:)=0;

    ii          = [1 2 3 1];
    jj          = [1 2 3 2];
    for k = 1 : 4
        i       = ii(k);
        j       = jj(k);
        % ground truth
        semilogx(yplus_ref, uiuj_ref(:,i,j)/flow.u_tau^2, '-', 'color', cmap(k,:), 'LineWidth', 2, 'DisplayName', 'DNS');
        hold on;
        % model
        semilogx(yplus, (uiuj_profile(:,i,j))/flow.u_tau^2, 'o', 'color', cmap(k,:), 'DisplayName', 'Model');
        % single point estimator
        semilogx(yplus, (uiuj_singlepoint(:,i,j)-noise_variance)/flow.u_tau^2, 'x', 'color', cmap(k,:), 'displayname', '1pt');
        semilogx(yplus, uiuj_train(:,i,j)/flow.u_tau^2, '^', 'color', cmap(k,:), 'DisplayName', 'Training');
    end
    legend
    %plot(x1vec, u_var_Suu, 'x-');
    pbaspect([4/3 1 1]);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    xlabel('$y^+ = (x_2+h)/\delta_\nu$','interpreter','latex','fontsize',font_size);
    ylabel('$\langle u_i u_j \rangle/u_\tau^2$','interpreter','latex','fontsize',font_size);
    xlim([1 180]);
    title(src_model_path);
end

%% plot error in variance
if b_plot_profile
    figure(fig_offset+4);
    clf;

    % account for noise variance when comparing
    uiuj_res        = uiuj_profile + shiftdim(eye(3),-1)*src_model.noiseVariance - uiuj_singlepoint;
    uiuj_train_res  = uiuj_profile - uiuj_train;
    
    ii          = [1 2 3 1];
    jj          = [1 2 3 2];
    for i = 1 : 3
        % error compared to single point estimator
        plot(yplus, uiuj_res(:,i,i)/flow.u_tau^2, 'x-', 'color', cmap(i,:), 'DisplayName', '1pt Delta');
        hold on;
        plot(yplus, uiuj_train_res(:,i,i)/flow.u_tau^2, 'o-', 'color', cmap(i,:), 'DisplayName', 'Training Delta');
    end
    semilogx([1 180],[1 1]*noise_variance/flow.u_tau^2, 'k--')
    semilogx([1 180],[0 0]*noise_variance/flow.u_tau^2, 'k:')

    pbaspect([4/3 1 1]);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    xlabel('$y^+ = (x_2+h)/\delta_\nu$','interpreter','latex','fontsize',font_size);
    ylabel('$\langle u_i u_j \rangle/u_\tau^2$','interpreter','latex','fontsize',font_size);
    xlim([1 180]);
    ylim([-1 1]*0.05);
    title(src_model_path);
end

%% show autocorrelation
if b_plot_autocorrelation
    figure(fig_offset+1);
    clf;
    imagesc(r2vec, x1vec, Ruu_x1x2/flow.u_tau^2);
    axis equal tight xy;
    xlabel('$r/h$','interpreter','latex','fontsize',font_size);
    ylabel('$y/h$','interpreter','latex','fontsize',font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
end

%% show power spectral density
if b_plot_premultiplied
    pos             = k2vec > 0;
    k2pos           = k2vec(pos);
    lambda_plus     = (2*pi./k2pos / flow.delta_nu);
    lambda_plus_ref = (2*pi./k2ref(k2ref>0) / flow.delta_nu);
    
    figure(fig_offset+2);
    clf;
    c_level         = [0:.1:1.2];
    %S=pcolor(yplus, lambda_plus, Suu_x1x2_premult(:,pos)');
    %set(S,'edgecolor','none','facecolor','interp');
    %hold on;
    contourf(yplus, lambda_plus, Suu_x1x2_premult(:,pos)', c_level, '-', 'color', 'k')
    hold on;
    
    contour(yplus_ref, lambda_plus_ref, Suu_ref_premult(:,k2ref>0)', c_level, '--', 'color', 'k')

    plot(15, 1000, 'r+');
    
    cb=colorbar;
    title(cb, '$E_{uu}\kappa_1/u_\tau^2$','interpreter','latex','fontsize',font_size);
    set(gca,'xscale','log','yscale','log');
    set(gca, 'xtick', [1 10 100]);
    %S = pcolor(2*pi./k2pos, x1vec, log10(Suu_x1x2(:,pos)));
    %set(S, 'EdgeColor', 'none');
    axis tight xy;
    pbaspect([1 1 1]);
    set(gca,'color',[1 1 1]*.9);
    ylabel('$\lambda_{1}^+ = 2\pi/\kappa_1\delta_\nu$','interpreter','latex','fontsize',font_size);
    xlabel('$y^+$','interpreter','latex','fontsize',font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    clim([0 1.2]);
    ylim(lambda_plus_ref([end 1]));
    xlim([1 180]);
end

%% line plot of power spectral density
if b_plot_PSD
    figure(fig_offset+3);
    clf;
    ix1_range  = [8 16 32];%[8 16 32];
    markers    = {'o-','s-','d-','x-'};
    offset     = [1 1/10 1/100];%

    Suu_x1x2_hat    = Suu_x1x2      / (flow.h * flow.u_tau^2);
    Suu_x1x2_ref_hat= Suu_x1x2_ref  / (flow.h * flow.u_tau^2);
    Suu_ref_hat     = Suu_ref       / (flow.h * flow.u_tau^2);

    for n = 1 : length(ix1_range)
        ix1    = ix1_range(n);
        legstr = sprintf('$y^+=%0.0f$, %s', yplus(ix1), dset_name);
        line   = semilogx(k2vec(k2vec>0) * flow.h, Suu_x1x2_hat(ix1,k2vec>0) * offset(n), markers{n}, ...
            'DisplayName', legstr, ...
            'LineWidth', 1.5,...
            'Color', marker_colour);
            
        hold on;

        ix1_ref= knnsearch(x1ref(:), x1vec(ix1));
        legstr = sprintf('$y^+=%0.0f$, Ref.', yplus_ref(ix1_ref));
        semilogx(k2ref(k2ref>0) * flow.h, ...
            Suu_ref_hat(ix1_ref,k2ref>0) * offset(n), ...
            markers{n},'color','k',...
            'LineWidth', 1.5, ...
            'DisplayName', legstr, ...
            'MarkerIndices', 1 : 4 : nnz(k2ref>0));

%         semilogx(k2ref(k2ref>0) * flow.h, ...
%             Suu_ref_hat(ix1_ref,k2ref>0) * offset(n)/2, ...
%             'k--',...
%             'LineWidth', 1.5, ...
%             'HandleVisibility','off');
%         semilogx(k2vec(k2vec>0) * flow.h, ...
%             Suu_x1x2_ref(ix1,k2vec>0) * offset(n) / ((flow.h * flow.u_tau^2)), ...
%             markers{n},'color','k',...
%             'LineWidth', 1.5, ...
%             'HandleVisibility','off');
    end
    
    plot([1 1]*k_seeding, [1e-7 2], ':', 'color', marker_colour,'HandleVisibility','off');
    set(legend, 'interpreter', 'latex');
    xlabel('$\kappa_1 h$','interpreter','latex','fontsize',font_size);
    ylabel('$E_{uu} / h u_\tau^2$','interpreter','latex','fontsize',font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
    set(gca,'yscale','log','ytick',10.^(-7:2));
    set(gca,'xscale','log','xtick', [.5 1 2 5 10 20 50]);
    pbaspect([4/3 1 1]);
    %ylim([1e-3 1e2  ]);
    ylim([1e-7 2])
    xlim([.5 50])
    %xlim([10 1000]);
end

%% plot transfer function
if b_plot_transfer
    figure(fig_offset+6);
    clf;
    
    H_transfer = Suu_x1x2 ./ Suu_x1x2_ref;
    
    for n = 1 : length(ix1_range)
        ix1    = ix1_range(n);
        legstr = sprintf('$y^+=%0.0f$, %s', yplus(ix1), dset_name);
        semilogx(k2vec(k2vec>0) * rho_p_mean^(-1/3), ...
            H_transfer(ix1,k2vec>0), ...
            markers{n},'color','k',...
            'LineWidth', 1.5, ...
            'Color', marker_colour, ...
            'DisplayName', legstr);
        hold on;
    end
    ylim([0 2]);
    pbaspect([4/3 1 1]);
    set(legend, 'interpreter', 'latex','location','northwest');
    set(gca,'xtick', [0.1 0.2 0.5 1 2 5 10]);
    xlabel('$\kappa_1 \rho_p^{-1/3}$','interpreter','latex','fontsize',font_size);
    ylabel('$E_{uu} / E_{uu,ref}$','interpreter','latex','fontsize',font_size);
    set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
end

%% plot two-point correlation
if b_plot_Ruu
    figure(fig_offset+5);
    clf;
    c_level = (0:8);
    contourf(r2vec, x1vec, Ruu_x1x2 / flow.u_tau^2, c_level, 'k--');
    hold on;
    contour(r2vec, x1vec, Ruu_x1x2_ref / flow.u_tau^2, c_level, 'k-');
    
    axis equal tight xy;
    colormap(brewermap(64,'Blues'))
end
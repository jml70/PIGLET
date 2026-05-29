%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% plot convergence of GPR

addpath([pwd '/../../']);
addpath([pwd '/../../../misc']);

makepath;

%% input parameters
src_dir             = 'L:\turtle\p512_decay';
src_pat             = '%s/bigbox%dx/t%06d/noise1/s%04d-linear0ic-%d.mat';

iter0               = 100 : 100 : 5000;
downsample          = 8;
timestep            = 16416;
sampleid            = 1;

font_size           = 28;
fig_offset          = 10;
b_plot_uncertainty  = 0;

%% load reconstruction
n_iter                  = length(iter0);
ui_mse_vav              = zeros(3, n_iter);
for it = 1 : n_iter
    %% load
    src_file            = sprintf(src_pat, src_dir, downsample, timestep, sampleid, iter0(it));
    fprintf('iter=%d, load %s\n', iter0(it), src_file);
    ds                  = load(src_file);
    %% calculate statistics of error
    ui_error            = ds.ui_recon-ds.ui_ref;
    ui_mse_vav(:,it)    = squeeze(mean(ui_error.^2, [1 2 3]));
end

%% plot error
figure(fig_offset+1);
clf;
plot(iter0, sum(ui_mse_vav,1)/ds.flow.u_prime^2, 'k.-');
xlabel('Iteration', 'Interpreter','latex','fontsize',font_size);
ylabel('$\langle |\Delta u|^2\rangle/{u''}^2$', 'Interpreter','latex','fontsize',font_size);
set(gca, 'FontSize', font_size, 'ticklabelinterpreter','latex');
ylim([.005 0.25])
set(gca,'yscale','log')
xlim([0 iter0(end)])
pbaspect([4/3 1 1]);

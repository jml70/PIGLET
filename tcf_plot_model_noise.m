%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% plot noise extracted from Gaussian Process model
font_size           = 20;
marker              = {'o-','s-','d-'};
cmap                = brewermap(6,'Dark2');

%% load data
tbl = readtable('noise.csv');
n_downsample_range = unique(tbl.n_downsample);
n_train_range      = unique(tbl.n_train);
[n_downsample,n_train] = ndgrid(n_downsample_range, n_train_range);
n_cases            = numel(n_downsample);

%% plot
figure(1);
clf;
sigma_ref=1e-2;

for k = 1 : n_cases
    sel             = tbl.n_downsample == n_downsample(k) ...
                    & tbl.n_train == n_train(k);
    
    plot(tbl.epoch(sel), tbl.noise_variance(sel)/sigma_ref^2, ...
        marker{n_train(k) == n_train_range}, ...
        'Color', cmap(n_downsample(k) == n_downsample_range,:), ...
        'LineWidth',1.5);
    hold on;
end
plot([0 5], [1 1], 'k--', 'DisplayName','Reference');

xlabel('Epoch','Interpreter','latex','FontSize',font_size);
ylabel('$\sigma_u^2/\sigma_{ref}^2$','Interpreter','latex','FontSize',font_size);
set(gca,'TickLabelInterpreter','latex','FontSize',font_size);
pbaspect([4/3 1 1]);
xlim([0 5]);
ylim([0 5]);
set(gca,'xtick',0:5);

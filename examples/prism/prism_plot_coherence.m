addpath([pwd '/../../'])
makepath;
addpath([pwd '/../../../misc'])

%% input parameters
src_dir                 = 'L:\ptvdata\SquarePrism\';
stat_pat                = '%s/%s/coherence.mat';

dset_list               = { 'DS10_FP10/120L25/epoch5/', ...
                            'DS50_FP10/120L25/epoch5/', ...
                            'DS90_FP10/120L25/epoch5'};
dset_list               = { 'DS10_FP10/VIC', ...
                            'DS50_FP10/VIC', ...
                            'DS90_FP10/VIC'};

isvic                   = contains(dset_list{1}, 'VIC');
if isvic
    marker               = '+';
else
    marker               = 'o';
end

cmap                    = brewermap(6, 'Dark2');
cmap_piglet             = [1,0,.5; 0.5, 0.25, 0.0; .22, .4, .7; 0, 0, 0];
marker_colour           = cmap_piglet(3,:);
marker_face_colour      = 'k';
fig_offset              = 10;

font_size               = 20;

%% load statistcs
n_dset                  = length(dset_list);
stats                   = cell(1,n_dset);

n_p_mean                = nan(1,n_dset);
n_p_total               = nan(1,n_dset);
rho_p_total             = nan(1,n_dset);
rho_p_mean              = nan(1,n_dset);
enst0_vavg              = nan(1,n_dset);
enst1_vavg              = nan(1,n_dset);
enst_vavg               = nan(1,n_dset);
delta_vavg              = nan(1,n_dset);

for n = 1 : n_dset
    %% load statistics
    stat_file           = sprintf(stat_pat, src_dir, dset_list{n});
    fprintf('loading %s\n', stat_file);
    try
        stats{n}        = load(stat_file);
        n_p_mean(1,n)   = mean(stats{n}.n_p_mean);
        rho_p_mean(1,n) = stats{n}.rho_p_mean;
        enst0_vavg(1,n) = stats{n}.enst0_vavg;
        enst1_vavg(1,n) = stats{n}.enst1_vavg;
        enst_vavg(1,n)  = stats{n}.enst_vavg;
        delta_vavg(1,n) = stats{n}.delta_vavg;
    catch
        warning('missing data for %s', stat_file)
    end
    
end
domain                  = stats{1}.domain;
flow                    = stats{1}.flow;

%% plot volume average enstrophy
figure(fig_offset+1);
if isvic
    legstr = 'VIC#';
else
    legstr = 'Linear';
    clf;
end

enst_norm = (flow.U0/flow.H)^2;

semilogy(rho_p_mean, enst_vavg/enst_norm, 'k-', ...
    'color', marker_colour, 'marker', marker, ...
    'LineWidth', 1.5, ...
    'DisplayName', ['$\omega^2$, ' legstr]);
hold on;
semilogy(rho_p_mean, delta_vavg/enst_norm, 'k--', ...
    'LineWidth', 1.5, ...
    'color', marker_colour, 'marker', marker, ...
    'DisplayName', ['$\Delta\omega^2$, ' legstr]);

%semilogy(rho_p_mean, (enst_vavg-delta_vavg)/enst_norm', 'r-', 'marker', marker);

pbaspect([4/3 1 1]);
xlim([0 rho_p_mean(3)/.9]);

set(legend,'interpreter','latex','location','northeast','numcolumns',2)
xlabel('$\rho_p$ [mm$^{-3}]$','Interpreter','latex');
ylabel('$\langle \omega^2 \rangle H^2 / U_\infty^2$', 'interpreter','latex','fontsize',font_size);
set(gca,'fontsize',font_size,'ticklabelinterpreter','latex','fontsize',font_size);
set(gca,'yscale','log');
ylim([.1 10])



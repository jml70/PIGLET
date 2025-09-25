addpath([pwd '/../misc/'])
makepath;

%% input parameters
src_dir                 = 'L:\ptvdata\SquarePrism\';

dset_id                 = 1;
dset_list               = {'ds10/120/epoch6/','ds50/120/epoch6/', 'ds90/120/epoch6/'};
dset_name               = {'GPR, 10%', 'GPR, 50%', 'GPR, 90%'};
stat_pat                = '%s/%s/kriging_statistics.mat';

%stat_pat                = '%s/%s/../../vicplus_statistics.mat';
% dset_name               = {'VIC+, 10%', 'VIC+, 50%', 'VIC+, 90%'};

model_pat               = '%s/%s/epoch%d/GPModel.mat';
model_file_fun          = @(epoch) sprintf(model_pat, src_dir, dset, epoch);

cmap                    = brewermap(6, 'Dark2');

marker                  = '+-';
marker_colour           = 'k';
marker_face_colour      = 'k';
fig_offset              = 100;
epoch_range             = 0:5;
maybeclf                = @() gcf;


font_size               = 20;

%% load statistcs
n_dset                  = length(dset_list);
stats                   = cell(1,n_dset);

n_p_cross               = nan(1,n_dset);
n_p_recon               = nan(1,n_dset);
ui_mse                  = nan(3,n_dset);
cv_uncertainty          = nan(3,n_dset);
noise_variance          = nan(3,n_dset);
for n = 1 : n_dset
    %% load statistics
    stat_file           = sprintf(stat_pat, src_dir, dset_list{n});
    fprintf('loading %s\n', stat_file);
    try
        stats{n}        = load(stat_file);
        ui_mse(:,n)     = stats{n}.ui_mse;
        noise_variance(:,n)=stats{n}.noise_variance;
        n_p_recon(1,n)   = mean(stats{n}.n_p_recon);
        n_p_cross(1,n)  = mean(stats{n}.n_p_cross); 
        cv_uncertainty(:,n) = stats{n}.cv_uncertainty_mean;
    catch
        warning('missing data for %s', stat_file)
    end
    
end
domain                  = stats{1}.domain;
n_p_total               = n_p_recon + n_p_cross;
rho_p_total             = n_p_total / prod(domain);
rho_p_recon             = n_p_recon / prod(domain);
rho_p_cross             = n_p_cross / prod(domain);
flow                    = stats{1}.flow;

%% plot volume average mean square error 
figure(fig_offset+1);
%clf;
isvic = contains(stat_file, 'vicplus');

cmap = brewermap(6,'Dark2');
legstr=dset_name;%sprintf('$N_p\\approx%0.0f$',round(n_p_mean/100)*100);
for c = 1 : 3
    
    if isvic 
        legstr = sprintf('VIC+, $u_%d$', c);
        marker='+-';
    else
        legstr = sprintf('GPR, $u_%d$', c);
    end

    plot(rho_p_recon, ui_mse(c,:)/flow.U0^2, marker, ...
        'LineWidth', 1.5, 'displayname', legstr, ...
        'color', cmap(c,:), 'HandleVisibility', 'on');
    hold on;
    
    plot([0 rho_p_total(1)], [1 1]*noise_variance(c,end)/flow.U0^2, ...
        'LineWidth', 1.5, 'LineStyle', ':', ...
        'color', cmap(c,:), 'HandleVisibility', 'off');
end

for c=1:3
    if ~isvic
        plot(rho_p_recon, cv_uncertainty(c,:)/flow.U0^2, 'o--', ...
            'LineWidth', 1.5, 'displayname', sprintf('Uncertainty, $u_%d$',c), ...
            'color', cmap(c,:), 'markerfacecolor', cmap(c,:));
    end
end

set(gca,'ColorOrderIndex', get(gca,'colororderindex')+1);
pbaspect([4/3 1 1]);
xlim([0 rho_p_total(1)]);

set(legend,'interpreter','latex','location','northeast','numcolumns',2)
xlabel('$\rho_p$ [mm$^{-3}]$','Interpreter','latex');
ylabel('$\langle \Delta u_i^2 \rangle / U_\infty^2$', 'interpreter','latex','fontsize',font_size);
set(gca,'fontsize',font_size,'ticklabelinterpreter','latex','fontsize',font_size);
%set(gca,'yscale','log');
ylim([0 .032])

%% plot z-score histogram


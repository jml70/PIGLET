addpath([pwd '/../../../misc/'])
addpath([pwd '/../../'])
makepath;

%% input parameters
src_dir                 = 'L:\ptvdata\SquarePrism\';

dset_list               = {'DS10_FP10/120L25/epoch5/', 'DS50_FP10/120L25/epoch5/', 'DS90_FP10/120L25/epoch5/'}; %'ds10/120/epoch6/','ds50/120/epoch6/', 'ds90/120/epoch6/'};
dset_list               = {'DS10_FP10/VIC/', 'DS50_FP10/VIC/', 'DS90_FP10/VIC/'};
dset_name               = {'Linear, 10%', 'Linear, 50%', 'Linear, 90%'};
stat_pat                = '%s/%s/statistics.mat';

%stat_pat                = '%s/%s/../../vicplus_statistics.mat';
% dset_name               = {'VIC+, 10%', 'VIC+, 50%', 'VIC+, 90%'};

cmap                    = brewermap(6, 'Dark2');
cmap_piglet             = [1,0,.5; 0.5, 0.25, 0.0; .22, .4, .7; 0, 0, 0];

marker                  = '+';
marker_colour           = cmap_piglet(3,:);
marker_face_colour      = 'k';
fig_offset              = 110;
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
isvic = contains(stat_file, 'VIC');

cmap = brewermap(6,'Dark2');
legstr=dset_name;%sprintf('$N_p\\approx%0.0f$',round(n_p_mean/100)*100);
linestyle = {':','-','--'};
for c = 2 : 3
    if isvic 
        legstr = sprintf('VIC#, $u_%d$', c);
        marker ='+';
    else
        legstr = sprintf('Nonlinear, $u_%d$', c);
    end

    plot(rho_p_recon, ui_mse(c,:)/flow.U0^2, marker, ...
        'LineWidth', 1.5, 'displayname', legstr, ...
        'linestyle', linestyle{c}, ...
        'color', marker_colour, 'HandleVisibility', 'on');
    hold on;
    
    plot([0 rho_p_total(1)], [1 1]*noise_variance(c,end)/flow.U0^2, ...
        'LineWidth', 1.5, 'LineStyle', linestyle{c}, ...
        'color', 'k', 'HandleVisibility', 'off');
end

for c=2:3
    if ~isnan(cv_uncertainty(1))
        plot(rho_p_recon, cv_uncertainty(c,:)/flow.U0^2, 'o--', ...
            'LineWidth', 1.5, 'displayname', sprintf('Uncertainty, $u_%d$',c), ...
             'linestyle', linestyle{c}, ...
        'color', marker_colour, 'MarkerFaceColor',marker_colour);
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


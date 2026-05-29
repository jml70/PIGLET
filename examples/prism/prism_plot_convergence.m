addpath([pwd '/../../'])
makepath;

%% input parameters
src_dir                 = 'L:\ptvdata\SquarePrism\';

dset_id                 = 3;
dset                    = {'DS10_FP10/120L25/','DS50_FP10/120L25/', 'DS50_TR10/120L25/', 'DS90_FP10/120L25/', 'DS50_tstep18/120blob25'};
dset                    = dset{dset_id};
dset_name               = dset;%'novar';

stat_pat                = '%s/%s/epoch%d/statistics.mat';
%stat_pat                = '%s/%s/epoch%d/../../vicplus_statistics.mat';
stat_file_fun           = @(epoch) sprintf(stat_pat, src_dir, dset, epoch);
model_pat               = '%s/%s/epoch%d/HomogeneousGP.mat';
model_file_fun          = @(epoch) sprintf(model_pat, src_dir, dset, epoch);

cmap                    = brewermap(6, 'Dark2');

marker                  = {'o:','s:','d:'};
marker_colour           = 'k';
marker_face_colour      = 'k';
fig_offset              = 100;
epoch_range             = 0:5;
maybeclf                = @() gcf;


font_size               = 20;

%% load statistcs
n_epoch                 = length(epoch_range);
stats                   = cell(1,n_epoch);

ui_mse                  = cell(1,n_epoch,1);
noise_variance          = cell(1,n_epoch);
for n = 1 : n_epoch
    %% load statistics
    epoch               = epoch_range(n);
    stat_file           = stat_file_fun(epoch);
    fprintf('loading %s\n', stat_file);
    try
        stats{n}        = load(stat_file);
        ui_mse{n}       = stats{n}.ui_mse;
        noise_variance{n}=stats{n}.noise_variance;
    catch
        warning('missing data for %s', stat_file)
        ui_mse{n}       =nan*ui_mse{1};
        noise_variance{n}=nan(3,1);
    end
    
end
ui_mse                  = cell2mat(ui_mse);
noise_variance          = cell2mat(noise_variance);

n_p_mean                = stats{1}.n_p_mean;
flow                    = stats{1}.flow;

%% load model options at last epoch
model_file          = model_file_fun(epoch);
fprintf('load model %s\n', model_file);
try
    mdl             = load(model_file, 'training');
    training        = mdl.training;
    disp(dset);
    disp(training);
    disp(noise_variance(:,end));
catch
    warning('missing model for %s\n', model_file);
end

%% plot volume average mean square error 
figure(fig_offset+1);
%clf;

cmap = colororder;
legstr=dset_name;%sprintf('$N_p\\approx%0.0f$',round(n_p_mean/100)*100);
for c = 1 : 3
    if c == 1
        visibility='on';
    else
        visibility='off';
    end
    plot(epoch_range, ui_mse(c,:).^0.5, marker{c}, ...
        'LineWidth', 1.5, ...
        'DisplayName', legstr, 'color', cmap(dset_id,:), 'HandleVisibility', visibility);
    hold on;
    plot(epoch_range, noise_variance(c,:).^0.5, marker{c}, ...
        'LineWidth', 1.5, 'LineStyle', '--', ...
        'DisplayName', legstr, 'color', cmap(dset_id,:), 'HandleVisibility', 'off');
end
set(gca,'ColorOrderIndex', get(gca,'colororderindex')+1);
pbaspect([4/3 1 1]);
xlim(epoch_range([1 end]));

set(legend,'interpreter','latex','location','northwest','numcolumns',1)
xlabel('Epoch','Interpreter','latex');
ylabel('RMSE $\langle \Delta u_i^2 \rangle^{1/2}$ [mm/s]', 'interpreter','latex','fontsize',font_size);
set(gca,'fontsize',font_size,'ticklabelinterpreter','latex','fontsize',font_size);
%set(gca,'yscale','log');
ylim([0 25])
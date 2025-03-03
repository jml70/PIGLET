addpath([pwd '/../shenfun/'])
makepath;

%% input parameters
src_dir                 = 'L:\shenfun\Re180\';

reference_stat_pat      = '%s/%s/reference/kriging_statistics.mat';
recon_stat_pat          = '%s/%s/epoch%d/kriging_statistics.mat';

dset_id                 = 5;%[4 5 6 10 11 12 13 14]
cmap                    = brewermap(6, 'Dark2');

dset_list               = ...
    {'downsample32x/noise0/72',     '$N_t=72, N_p=900$',          'o-', cmap(1,:), 'none', 0;
     'downsample32x/noise0/360',    '$N_t=360, N_p=900$',         'o-', cmap(2,:), 'none', 0;
     'downsample32x/noise0/1512',   '$N_t=1512, N_p=900$',        'o-', cmap(3,:), 'none', 0;
     'downsample32x/noise1/72',     '$N_t=72, N_p=900$',    'o-', cmap(1,:), 'none', 0;
     'downsample32x/noise1/72u',    '$N_t=360, N_p=900$',   'o-', cmap(2,:), 'none', 0;
     'downsample32x/noise1/1512',   '$N_t=1512, N_p=900$',  'o-', cmap(3,:), 'none', 0;
     'downsample8x/noise0/72',     '$N_t=72, N_p=3600$',          's-', cmap(1,:), 'none', 0;
     'downsample8x/noise0/360',    '$N_t=360, N_p=3600$',         's-', cmap(2,:), 'none', 0;
     'downsample8x/noise0/1512',   '$N_t=1512, N_p=3600$',        's-', cmap(3,:), 'none', 0;
     'downsample8x/noise1/72',     '$N_t=72, N_p=3600$',    's-', cmap(1,:), 'none', 0;
     'downsample8x/noise1/360',    '$N_t=360, N_p=3600$',   's-', cmap(2,:), 'none', 0;
     'downsample8x/noise1/1512',   '$N_t=1512, N_p=3600$',  's-', cmap(3,:), 'none', 0;
     'downsample2x/noise1/72',     '$N_t=72, N_p=14600$',         'd-', cmap(1,:), 'none', 0;
     'downsample2x/noise1/360',    '$N_t=360, N_p=14600$',   'd-', cmap(2,:), 'none', 0; };

dset                    = dset_list{dset_id,1};
dset_name               = dset_list{dset_id,2};
marker                  = dset_list{dset_id,3};
marker_colour           = dset_list{dset_id,4};
marker_face_colour      = dset_list{dset_id,5};
fig_offset              = dset_list{dset_id,6};


src_dir                 = 'L:\shenfun\Re180\';
epoch_range             = 0:5;
maybeclf                = @() gcf;

stat_file_fun           = @(epoch) sprintf(recon_stat_pat, src_dir, dset, epoch);

font_size               = 20;

%% load statistcs
n_epoch                 = length(epoch_range);
stats                   = cell(1,n_epoch);

ui_mse_vav              = cell(1,1,n_epoch);
ui_mse_profile          = cell(1,1,n_epoch);

for n = 1 : n_epoch
    epoch               = epoch_range(n);
    stat_file           = stat_file_fun(epoch);
    fprintf('loading %s\n', stat_file);
    try
        stats{n}            = load(stat_file);
        ui_mse_vav{n}       = stats{n}.ui_mse_vav;
        ui_mse_profile{n}   = stats{n}.ui_mse_profile;
    catch
        warning('missing data for %s', stat_file)
        ui_mse_vav{n}=nan*ui_mse_vav{1};
        ui_mse_profile{n}=nan*ui_mse_profile{1};
    end
end
ui_mse_vav              = shiftdim(cell2mat(ui_mse_vav), 1);
ui_mse_profile          = cell2mat(ui_mse_profile);

n_p_mean                = stats{2}.n_p_mean;
flow                    = stats{2}.flow;

%% load statistics of reference
reference_file          = sprintf(reference_stat_pat, src_dir, dset);
fprintf('loading %s\n', reference_file);
% reference               = load(reference_file);

%% plot volume average mean square error 
figure(fig_offset+1);
hold on;

legstr=dset_name;%sprintf('$N_p\\approx%0.0f$',round(n_p_mean/100)*100);
plot(epoch_range, sum(ui_mse_vav,1)/flow.u_tau^2, marker, ...
    'color', marker_colour, ...
    'MarkerFaceColor', marker_face_colour, ...
    'LineWidth', 1.5, ...
    'DisplayName', legstr);
hold on;
% plot(epoch_range([1 end]), [1 1]*sum(reference.ui_mse_vav)/flow.u_tau^2, '--', ...
%     'color', marker_colour, ...
%     'LineWidth', 1.5, ...
%     'HandleVisibility','off');
pbaspect([4/3 1 1]);
xlim(epoch_range([1 end]));

set(legend,'interpreter','latex','location','northwest','numcolumns',3)
xlabel('Epoch','Interpreter','latex');
ylabel('$\langle \Delta u_i^2 \rangle / u_\tau^2$', 'interpreter','latex','fontsize',font_size);
set(gca,'fontsize',font_size,'ticklabelinterpreter','latex','fontsize',font_size);
set(gca,'yscale','log');
ylim([3e-2 1])

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% convert Eulerian correlation data to IsotropicTwoPointTwoTimeCorrelation
addpath([pwd '/fastspcol'])
%% input parameters
sim_dir             = 'L:\turtle\p512';
sim_name            = 'p512';
sim_pat             = '%s/%s.h5';
lagrangian_pat      = '%s/%s_p%06d_p%06d_eulerian_reference.mat';
eulerian_pat        = '%s/%s_eulerian_t%06d_t%06d_lag%+06d.mat';

iter_correl         = 8160 : 1024 : 16352;% 8192 : 32 : 8192;
delta_iter          = [0];
r_max               = 2*pi*64/512*sqrt(3);
font_size           = 20;

%% load Eulerian two point correlation
n_delta             = length(delta_iter);
eulerian_lags       = unique(delta_iter - delta_iter');
n_eulerian_lags     = length(eulerian_lags);
euler_ary           = cell(1,n_eulerian_lags);
for n = 1 : n_eulerian_lags
    eulerian_correl     = sprintf(eulerian_pat, sim_dir, sim_name, iter_correl([1 end]), eulerian_lags(n));
    fprintf('loading Eulerian two-point correlation: %s\n', eulerian_correl);
    euler               = load(eulerian_correl);
    euler_ary{n}        = euler;
end
% get reference velocity variance
ilag0               = find(eulerian_lags == 0);
uvar_ref            = ppval(euler_ary{ilag0}.pp_uu_LL, 0);

%% build two point correlation object
x                   = euler.rvec;
dx                  = mean(diff(x));
ok                  = x <= r_max;
rvec                = x(ok);

correlation         = IsotropicTwoPointTwoTimeCorrelation(rvec, delta_iter);
for ip = 1 : correlation.n_covar
    % evaluate correlation function
    RLL             = ppval(euler_ary{ip}.pp_uu_LL, rvec);
    RNN             = ppval(euler_ary{ip}.pp_uu_NN, rvec);
    [m,n,~]         = find(correlation.pairmap == ip, 1);
    correlation.assign(RLL, RNN, m, n);
end

%% evaluate
[RLL, RNN]  = correlation.correlation(rvec);
[RLL1, RNN1]= correlation.correlation(rvec, 1);
RNN_cont    = RLL + 1/2*rvec(:).*RLL1;

%% save
correl_file = sprintf(lagrangian_pat, sim_dir, sim_name, iter_correl([1 end]));
fs.correlation = correlation;
fs.delta_iter  = delta_iter;
fprintf('saving to %s\n', correl_file);
save(correl_file, '-struct', 'fs');

%% plot correlation functions
figure(1);
clf;
k0  = find(delta_iter==0);
ip0 = correlation.pairmap(k0,k0);


mrange = 1 : 1 : n_delta;
nrange = 1 : 1 : n_delta;

cmap   = brewermap(correlation.n_covar, 'Dark2');

for im = 1 : n_delta
    % plot correlation function for lag
    for in = 1 : n_delta
        %% reference Eulerian correlation
        ip      = correlation.pairmap(im,in);
        lag     = abs(correlation.lags(ip));
        RLL_ref = ppval(euler_ary{ip}.pp_uu_LL, rvec);
        RNN_ref = ppval(euler_ary{ip}.pp_uu_NN, rvec);
        color   = cmap(ip, :);
        
        %% longitudinal correlation function
        subplot(1,2,1);
        hold on;
        legstr = sprintf('$t_1 = %d, t_2 = %d$', delta_iter([im in]));
        plot(rvec, RLL(:, ip) / RLL(1, ip0), '+-', 'Color', color, 'DisplayName', legstr);
        % reference Eulerian correlation
        plot(rvec, RLL_ref / uvar_ref, '--', 'Color', .8*color, 'linewidth', 2);

        %% transverse correlation function
        subplot(1,2,2);
        hold on;
        plot(rvec, RNN(:, ip) / RNN(1, ip0),  '+-', 'Color', color,  'DisplayName', legstr);
        plot(rvec, RNN_cont(:, ip) / RNN(1, ip0), 'o-', 'Color', color, 'HandleVisibility', 'off');
        % reference Eulerian correlation
        plot(rvec, RNN_ref / uvar_ref, '--', 'Color', .8*color, 'linewidth', 2);
    end
end
ystr = {'$R_{LL}$', '$R_{NN}$'};
for c = 1 :2
    % longitudinal 
    subplot(1,2,c);
    xlabel('$r$', 'interpreter', 'latex', 'fontsize', font_size);
    ylabel(ystr{c}, 'interpreter', 'latex', 'fontsize', font_size);
    set(gca,'ticklabelinterpreter','latex','fontsize',font_size);
    pbaspect([4/3 1 1]);
    ylim([-.1 1]);
    xlim(rvec([1 end]));
    grid on;
end
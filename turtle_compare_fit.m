%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% compare fit of isotropic gaussian process model to histogram data
addpath(genpath([fileparts(mfilename('fullpath')) '/core']));

%% input parameters
sim_dir             = 'L:\turtle\p512';
sim_name            = 'p512';
sim_pat             = '%s/%s.h5';
downsample_range    = [2 8 32];
n_p_mean            = [2^13 2^11 2^9];
box_size            = 2*pi/8;
rho_p_mean          = n_p_mean/box_size^3;
noise_range         = 3;%[0 1 3];
correl_pat          = '%s/downsample%dx/noise%d/GPModel_kmax1.mat';
font_size           = 20;

%% load hdf5 with statistics
sim_file            = sprintf(sim_pat, sim_dir, sim_name);
fprintf('loading simulation information from %s\n', sim_file);
flow                = turtle_parameters(sim_file);
nu                  = flow.parameters.nu;
epsilon_ref         = nu*flow.moments.enstrophy(512);
tau_eta_ref         = 1/sqrt(flow.moments.enstrophy(512));
eta_ref             = sqrt(nu*tau_eta_ref);
flow.epsilon        = flow.nu/flow.tau_eta^2;
noise_variance_ref  = (noise_range*1e-2*flow.u_prime).^2;

%% load model
n_downsample        = length(downsample_range);
n_noise             = length(noise_range);
RLL                 = cell(n_downsample, n_noise);
RNN                 = cell(n_downsample, n_noise);
RLL0                = zeros(n_downsample, n_noise);
noise_variance      = zeros(n_downsample, n_noise);
epsilon             = zeros(n_downsample, n_noise);

for i = 1 : n_downsample
    for j = 1 : n_noise
        %% load model
        correl_file = sprintf(correl_pat, sim_dir, downsample_range(i), noise_range(j));
        fprintf('loading %s\n', correl_file);
        fs          = load(correl_file);
        correlation = fs.correlation;

        %% evaluate model
        rvec                = correlation.rvec;
        [RLL{i,j}, RNN{i,j}]= correlation.correlation(rvec);
        RLL0(i,j)           = correlation.correlation(0);
        noise_variance(i,j) = correlation.noiseVariance;

        %% evaluate dissipation from fit
        % evaluate mean square gradient from correlation function
        [dRLL2_0,dRNN2_0]   = correlation.correlation(0, 2);
        du1dx1_sq           = -dRLL2_0(1);
        epsilon(i,j)        = 15*nu*du1dx1_sq;
    end
end

%% compare estimates
figure(1);
clf;
marker = {'o-', 's-', 'd-'};

for j = 1 : n_downsample
    % disspation
    yyaxis left;
    legstr = sprintf('$\\rho_p \\eta^3 = %0.1f \\times 10^{-3}$', rho_p_mean(j)*1e3*eta_ref^3);
    plot(sqrt(noise_variance_ref) / flow.u_prime, ...
        epsilon(j,:)/epsilon_ref, ...
        marker{j}, ...
        'DisplayName', legstr)
    %legstr = sprintf('$\\sigma = %0.2f u''$', sqrt(noise_variance_ref(j)) / flow.u_prime);
    %legstr = sprintf('$\\epsilon/\\epsilon_{ref}, \\sigma = %0.2f u''$', noise_variance_ref(j));
    %semilogx(rho_p_mean*eta_ref^3, epsilon(:,j)/epsilon_ref, marker{j}, 'DisplayName', legstr);
    hold on;
    
    % noise level
    yyaxis right;
    %legstr = sprintf('$\\sigma/u'', \\sigma = %0.2f u''$', noise_variance_ref(j));
    %semilogx(rho_p_mean*eta_ref^3, sqrt(noise_variance(:,j))/flow.u_prime, marker{j}, 'HandleVisibility', 'off');
    plot(sqrt(noise_variance_ref) / flow.u_prime, ...
        sqrt(noise_variance(j,:))/flow.u_prime, ...
        marker{j}, ...
        'HandleVisibility', 'off')
    hold on;
end
yyaxis left;
plot([0 .03], [1 1], 'k:', 'LineWidth', 2, 'HandleVisibility','off')

yyaxis right;
plot([0 0.03], [0 0.03], 'k--', 'LineWidth', 2, 'HandleVisibility','off')

pbaspect([4/3 1 1]);
set(gca,'TickLabelInterpreter','latex','FontSize',font_size);

xlabel('$\sigma/u''$','Interpreter','latex','fontsize',font_size);

yyaxis left;
ylabel('$\epsilon/\epsilon_{ref}$','Interpreter','latex','fontsize',font_size);
ylim([0.75 1.25]);

yyaxis right;
ylabel('$\sigma_{MLE}/u''$','Interpreter','latex','fontsize',font_size);
ylim([0 3.2e-2]);
set(legend, ...
    'interpreter','latex', ...
    'fontsize', font_size, ...
    'location','southeast');


%% compare correlation function
figure(2);
clf;
for i = 1 : n_downsample
    for j = 1 : n_noise
        hold on;
        plot(rvec, RLL{i,j});
        plot(rvec, RNN{i,j});
    end
end



%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
% perform Kriging reconstruction of turbulent channel flow
addpath([pwd '/../shenfun']);
addpath([pwd '/../misc']);
makepath;

%% input parameters
src_dir         = 'L:\shenfun\Re180\';
correl_pat      = '%s/downsample32x/noise0/CFC_50000_60000_100_Pad_WarmStart.mat';
input_pat       = '%s/downsample32x/t%06d/s%04d-noise0-pad.mat';
subdomain_range = 1 : 72;
tstep           = 50000 : 100 : 60000;

u_noise_var     = 0;        % noise variance
n_downsample    = 1;        % factor by which to downsample particles

%% start parallel pool
pool            = gcp('nocreate');
if isempty(pool)
    pool        = parpool('Threads');
end        

%% domain for two point correlation
input_file      = sprintf(input_pat, src_dir, tstep(1), subdomain_range(1));
fprintf('loading prototype particle cloud from %s\n', input_file);
ds              = load(input_file);
flow            = ds.flow;
simname         = ds.simname;

% define linearly spaced grid for x1 coordinate
x1vec           = linspace(-1,0,65);
x1prime         = x1vec;
% use truncated grid for x2, x3 coordinate
if ~isfield(ds, 'x2vec')
    ds.x2vec    = ds.x2ref;
    ds.x3vec    = ds.x3ref;
end
dx2             = mean(diff(ds.x2vec));
dx3             = mean(diff(ds.x3vec));
%assert(mod(ds.domain(2)/dx2, 2) == 1, 'domain needs to be an odd multiple of dx')
%assert(mod(ds.domain(3)/dx3, 2) == 1, 'domain needs to be an odd multiple of dx')

x2vec           = dx2*(-length(ds.x2vec)+1 : length(ds.x2vec)-1); %[-ds.x2vec(1, end:-1:2), ds.x2vec];
x3vec           = dx3*(-length(ds.x3vec)+1 : length(ds.x3vec)-1); %[-ds.x3vec(1, end:-1:2), ds.x3vec];
xwall           = x1vec(1);
n_grid          = [length(x1prime) length(x1vec) length(x2vec) length(x3vec)];

% create two point correlation object
correlation     = ChannelFlowCorrelation(x1vec, x2vec, x3vec, xwall);

%% report
fprintf('    simulation domain is %.3f x %.3f x %.3f\n', ds.flow.domain);
fprintf('reconstruction domain is %.3f x %.3f x %.3f\n', ds.domain_lim);
fprintf('correlation domain is %.3f x %.3f x %.3f\n', correlation.domain);
fprintf('                    = %.3f x %.3f x %.3f input domain size\n', ...
    correlation.domain./ds.domain);

if ds.domain(2) < correlation.domain(2)/2 || ds.domain(3) < correlation.domain(3)/2
    warning('domain size is smaller than correlation periodicity. unexpected results may occur');
end

%% iterate over timesteps
for it0 = tstep
    %% iterate over subdomains
    for s = subdomain_range
        %% load particle cloud
        t_add   = tic;
        fprintf('loading particle cloud %2d at t=%d ...\n', s, it0);
        input_file      = sprintf(input_pat, src_dir, it0, s);
        ds              = load(input_file);

        %% downsample
        assert(length(ds.xp) == 2);
        n_p0            = size(ds.xp{1}, 2);
        n_p             = floor(n_p0/n_downsample);
        fprintf('   truncating %d particles down to %d particles\n', n_p0, n_p);
        ds.up           = {    (ds.xp{2}(:, 1:n_p) - ds.xp{1}(:,1:n_p))/(ds.t(2)-ds.t(1))};
        ds.xp           = {1/2*(ds.xp{2}(:, 1:n_p) + ds.xp{1}(:,1:n_p))};
    
        %% add to mean flow correlation
        correlation.addMeanTrainingData(ds.xp, ds.up);
        fprintf('   took %0.3fs\n', toc(t_add));
    end
end

%% evaluate fit to mean flow
lambdaU     = 1e-14;
Ui_fit      = correlation.fitMeanFlow(lambdaU);
%uiuj_fit    = UiUj_fit - Ui_fit .* permute(Ui_fit, [1 3 2]);

x1fine      = linspace(-1, 0, 1e4);
[~, Ui_fine]= correlation.reynolds([1;0;0]*x1fine, [0;0;0]*x1fine);

%% save to file
correl_file = sprintf(correl_pat, src_dir);
fprintf('saving to %s\n', correl_file);
save(correl_file, ...
    'src_dir', 'simname', 'flow', 'input_pat', ...
    'n_downsample','subdomain_range', 'tstep', ...
    'correlation', '-v7.3');
fprintf('done\n');


%% plot fit to mean flow
figure(1);
clf;
plot(x1fine, Ui_fine(2,:)/flow.u_tau, 'r-');
hold on;
plot(x1vec, Ui_fit(:,2)/flow.u_tau, 'ro');

xlim([-1 0]);
xlabel('$y/h$', 'interpreter', 'latex', 'fontsize', 20);
ylabel('$U^+$', 'interpreter', 'latex', 'fontsize', 20);
set(gca,'TickLabelInterpreter','latex', 'fontsize', 20);
pbaspect([4/3 1 1]);

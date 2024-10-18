addpath([pwd '/../misc/']);

%% input parameters
src_dir             = 'L:\shenfun\Re180\';
simname             = 'p512';
recon_pat           = '%s/downsample%dx/t%06d/s%04d-noise0.mat';
subdomain_range     = 1:72;

downsample          = 2;
trange              = 50000 : 500 : 60000;

font_size           = 28;
fig_offset          = 10;

%% load sample
src_file            = sprintf(recon_pat, src_dir, downsample, trange(1), subdomain_range(1));
fprintf('loading reconstruction from %s\n', src_file);
fs                  = load(src_file);

n_x1                = 65;
x1edges             = linspace(-1,0,n_x1);
x1bins              = 1/2*(x1edges(1:end-1) + x1edges(2:end));
x1hist              = zeros(1, n_x1-1);

%% iterate over reconstruction
n_sample            = length(subdomain_range);

for tstep = trange
    for s = 1 : n_sample
        %% load
        sampleid            = subdomain_range(s);
        src_file            = sprintf(recon_pat, src_dir, downsample, tstep, sampleid);
        fprintf('loading reconstruction from %s\n', src_file);
        fs                  = load(src_file);
        x1hist              = x1hist + histcounts(fs.xp{1}(1,:), x1edges);
    end
end

%% plot
figure(1);
clf;
plot(x1bins, x1hist, '.-');

%% input parameters
src_dir                 = 'L:\turtle\p512\';
stat_pat                = '%s/downsample%dx/t016352/noise0/vicplus_statistics.mat';
n_downsample_range      = [2 8 32];

%% 
n_cases                 = length(n_downsample_range);
n_p_mean                = zeros(1,n_cases);


for i = 1 : n_cases
    stat_file               = sprintf(recon_stat_pat, src_dir, n_downsample);
    fprintf('loading statistics from %s\n', stat_file);
    stats               = matfile(stat_file);
    n_p_mean(i)         = stats.n_p_mean;
                        

n_downsample            = 32;
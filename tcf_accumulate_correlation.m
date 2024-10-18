%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% accumulate training data from ChannelFlowCorrelation objects 
addpath([pwd '/../shenfun']);
addpath([pwd '/../L-BFGS-B/Matlab']);

%% input parameters
if isunix
    src_dir     = '/scratch/jml1g18/tcf/Re180/';
else
    %src_dir     = 'L:\shenfun\Re180\';
    src_dir     = 'L:\turtle\p512\';
end
correl_pat      = '%s/downsample8x/noise0/CFC_%05d.mat';
output_pat      = '%s/downsample8x/noise0/CFC_%05d_%05d_500.mat';
%correl_pat      = '%s/downsample32x/TwoPointThreeTimeCorrelation_t%06d.mat';
%output_pat      = '%s/downsample32x/TwoPointThreeTimeCorrelation_t%06d_t%06d_1024.mat';
tstep           = 50000 : 500 : 60000;%50e3 : 500 : 60e3;8160 : 1024 : 8160;% 2^14;%

%% load initial ChannelFlowCorrelation object
correl_file     = sprintf(correl_pat, src_dir, tstep(1));
fprintf('loading correlation from %s\n', correl_file);
fs              = load(correl_file);
correlation     = fs.correlation;

%% accumulate
n_step          = length(tstep);
for it = 2 : n_step
    correl_file = sprintf(correl_pat, src_dir, tstep(it));
    fprintf('loading correlation from %s\n', correl_file);
    try
        fs          = load(correl_file);
        correlation.accumulate(fs.correlation);
    catch
        warning('failed to add %s', correl_file);
    end
end

%% save
output_file     = sprintf(output_pat, src_dir, tstep([1 end]));
fprintf('Saving to %s\n', output_file);
fs.correlation = correlation;
save(output_file, '-struct', 'fs','-v7.3');
fprintf('done\n');

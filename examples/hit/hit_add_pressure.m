
%% input parameters
if isunix
    sim_dir         = '/scratch/jml1g18/turtle/p512_decay/';
else
    sim_dir         = 'L:\turtle\p512_decay';
end
reference_pat       = '%s/bigbox%dx/t%06d/s%04d-noise0.mat';
recon_pat           = '%s/bigbox%dx/t%06d/noise1/s%04d-linear128-2000.mat';
n_downsample        = 2;          % factor by which to downsample particles
tstep               = 16384+32;%9184;            % timestep to begin at
src_range           = 1 : 64;

%% load 
for s = src_range
    %% load pressure from reference
    ref_file        = sprintf(reference_pat, sim_dir, n_downsample, tstep, s);
    fprintf('loading pressure from %s\n', ref_file);
    ref             = load(ref_file, 'p_ref');

    %% add to reconstruction file
    dst_file        = sprintf(recon_pat, sim_dir, n_downsample, tstep, s);
    fprintf('modifying %s\n', dst_file);
    recon           = matfile(dst_file,'Writable',true);
    recon.p_ref     = ref.p_ref;
    clear recon;
end

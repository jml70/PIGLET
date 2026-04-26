%{
3.1.1. TR cases

The flow field at timestep 24 (from the sequence starting at 0) needs to be supplied for each seeding density situation. Providing the output also at timestep 2 is optional. The file name has to follow:

ZZZZ_DA_CASE01_TR_ppp_0_AAA_PartFile_BBBB.h5

where XXXXX corresponds to the acronym / short name of your algorithm (3 characters minimum,  no space, only [A-Z0-9a-z]_-@ chars) as indicated in the corresponding field of the upload form (i.e. both should match, including for upper and lower case letters), AAA is the fractional value of the seeding density in ppp (e.g. 001 for 0.001 ppp images) and BBBB is the snapshot number (e.g. 0002 or 0024). ZZZZ is a free string to identify your result (free number of characters), but should contain no space.

3.1.2. FP cases
The flow field at the time in the middle of the second and third pulses (centre of the sequence) needs to be supplied for each seeding density situation. The file name has to follow:

ZZZZ_DA_CASE01_FP_ppp_0_AAA.h5

where XXXXX corresponds to the acronym / short name of your algorithm (3 characters minimum,  no space, only [A-Z0-9a-z]_-@ chars) as indicated in the corresponding field of the upload form (i.e. both should match, including for upper and lower case letters), AAA is the fractional value of the seeding density in ppp (e.g. 001 for 0.001 ppp images).

ZZZZ is a free string to identify your result (free number of characters), but should contain no space.
3.1.3. TP cases
The flow field at the time in the middle of the two pulses needs to be supplied for each seeding density situation. The file name has to follow:

ZZZZ_DA_CASE01_TP_ppp_0_AAA.h5

where XXXXX corresponds to the acronym / short name of your algorithm (3 characters minimum,  no space, only [A-Z0-9a-z]_-@ chars) as indicated in the corresponding field of the upload form (i.e. both should match, including for upper and lower case letters), AAA is the fractional value of the seeding density in ppp (e.g. 001 for 0.001 ppp images). ZZZZ is a free string to identify your result (free number of characters), but should contain no space.
%}

%% input parameters
src_dir             = 'L:\DAChallenge\DA_CASE01_12092025\DA_CASE01_TR\';
src_pat             = '%s/DA_CASE01_TR_ppp_0_%03d/CV00-SP/s0024-nonlin192.mat';
% ZZZZ_DA_CASE01_TR_ppp_0_AAA_PartFile_BBBB.h5
dst_pat             = '%s/PIGLET-NONLIN_DA_CASE01_TR_ppp_0_%03d_PartFile_0024.h5';
dst_mat_pat         = '%s/PIGLET-NONLIN_DA_CASE01_TR_ppp_0_%03d_PartFile_0024.mat';
ppp_range           = [1 10 50 200];

%% export data
for ppp = ppp_range
    src_file    = sprintf(src_pat, src_dir, ppp);
    dst_file    = sprintf(dst_pat, src_dir, ppp);
    dst_matfile = sprintf(dst_mat_pat, src_dir, ppp);

    fprintf('loading      %s\n', src_file);
    V           = load(src_file);
    fprintf('exporting to %s\n', dst_file);
    case1_generate_DA_output(V, dst_file);
    fprintf('copying to %s\n', dst_matfile);
    copyfile(src_file, dst_matfile);
end

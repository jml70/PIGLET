function [pos,id] = case1_readdata(src_file)
    rawdata     = readmatrix(src_file, 'NumHeaderLines',3);
    pos         = rawdata(:, 1:3)' * 1e-3; % convert to m
    id          = rawdata(:, 4)';
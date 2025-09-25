function [last, lastfile] = find_last_file(filefun, start)
    % last = find_last_file(filefun, start)
    % 
    % Search for the last file in a series
    %   filefun(start), filefun(start+1), ...
    %
    % filefun(index) returns the filename assocated with index
    % last is the index of the last file that exists in the series
    % 
    % Input:
    %   filefun     function handle to generate filenames
    %   start       starting point for search
    % Output:
    %   last        index of last file in series
    %   lastfile    name of last file in series

    last = start;
    fname= filefun(start);
    if ~exist(fname, 'file')
        error('Starting file %s does not exist', fname);
    end

    while exist(filefun(last+1), 'file')
        last = last+1;
    end
    lastfile = filefun(last);
end
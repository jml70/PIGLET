function obj = filterLength(obj, min_length, max_length)
    % filterLength(obj, min_length, max_length)
    % filters tracks based on their length
    %
    % Inputs:
    %   min_length  (1,1) double   - minimum track length to keep
    %   max_length  (1,1) double   - maximum track length to keep
    arguments
        obj         (1,1)   TrackSet
        min_length  (1,1)   double {mustBeNonnegative} = 0
        max_length  (1,1)   double {mustBeNonnegative} = Inf
    end

    % filter tracks based on their length
    lengths     = [obj.tracks.length];
    keep        = lengths >= min_length & lengths <= max_length;
    obj.tracks  = obj.tracks(keep);
    obj.nTracks = sum(keep);
end
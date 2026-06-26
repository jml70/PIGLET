function transform(obj, R, dx)
    % transform(obj, R, dx)
    % transforms the tracks by a rotation matrix R and translation vector dx
    % 
    % x -> R*x + dx
    %
    % Inputs:
    %   R   (3,3) double   - rotation or scaling matrix
    %   dx  (3,1) double   - translation vector
    arguments
        obj     (1,1)   TrackSet
        R       (3,3)   double = eye(3)
        dx      (3,1)   double = [0; 0; 0]
    end

    % transform the tracks
    new_tracks = cell(1,obj.nTracks);
    for n = 1 : obj.nTracks
        % 3,N position matrix for this track
        trk    = obj.tracks(n);
        trk.position = R * trk.position + dx;
        new_tracks{n} = trk;
    end
    obj.tracks = cell2mat(new_tracks);
    % transform the bounds
    % bounds is 2x3, so we need to transpose R to apply the rotation correctly
    obj.bounds = obj.bounds * R' + dx'; 
end
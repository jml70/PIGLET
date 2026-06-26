function clip(obj, newBound)
    % clip(obj, newBound)
    % clips the tracks to a new bounding box
    % Inputs:
    %   newBound    (2,3) double   - new bounding box [xmin, ymin, zmin; xmax, ymax, zmax]
    arguments
        obj         (1,1)   TrackSet
        newBound    (2,3)   double
    end

    %% sanity check input
    newBound = sort(newBound, 1, "ascend"); % ensure bounds are in the correct order
    assert(all(newBound(1,:) < newBound(2,:)), 'Invalid bounding box: min values must be less than max values.');

    %% clip the tracks to the new bounding box
    newTracks = {};
    for n = 1 : obj.nTracks
        % find range of frames where track is inside bounds
        inside = all(obj.tracks(n).position >= newBound(1,:)' & obj.tracks(n).position <= newBound(2,:)', 1);
        % skip this track if it is completely outside the new bounds
        if ~any(inside)
            continue;
        end
        % find contiguous segments of the track that are inside the new bounds
        segments    = bwlabeln(inside);
        nSegments   = max(segments);
        for s = 1 : nSegments
            % find points on this segment
            idx         = find(segments == s);
            % do not bother with tracks < 4 
            track_length= length(idx);
            if track_length < 4
                continue;
            end
            % add new track
            newTrack    = struct('time', obj.tracks(n).time(idx), ...
                'timestep', obj.tracks(n).timestep(idx), ...
                'length', length(idx), ...
                'position', obj.tracks(n).position(:, idx), ...
                'intensity', obj.tracks(n).intensity(idx), ...
                'track_id', length(newTracks)+1);
            newTracks{end+1} = newTrack; %#ok<AGROW>
        end
    end
    newTracks   = cell2mat(newTracks);
    
    %% update the tracks
    obj.tracks  = newTracks;
    obj.nTracks = length(newTracks);
    % update the bounds
    obj.bounds  = newBound;
end
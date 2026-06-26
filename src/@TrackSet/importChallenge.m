function importChallenge(obj, time, paths)
    % importChallenge(obj, time, path)
    % import tracks from the 2nd Data Assimilation Challenge
    % 
    % The challenge data consists of a series of text files, one for each frame, containing the particle positions and identifiers. 
    % This function reads the data from the text files and constructs a TrackSet object containing the tracks.
    % 
    % The text files are expected to have 4 columns: x, y, z, id
    % The first 3 columns are the particle positions in mm
    % The fourth column is the particle identifier (an integer index)
    % 
    % Inputs:
    %   time    (1,nFrames) double   - time axis for the recording
    %   paths   (1,nFrames) cell     - cell array of paths to the track files for each frame
    arguments
        obj     (1,1)   TrackSet
        time    (1,:)   double      % time axis for the recording
        paths   (1,:)   cell        % cell array of paths to the track files for each frame
    end

    %% set time axis and frame rate
    obj.time        = time;
    obj.nFrames     = length(time);
    obj.frameRate   = 1 / min(diff(time));

    %% import particle clouds
    pos_t           = cell(1, obj.nFrames);
    id_t            = cell(1, obj.nFrames);
    for f = 1 : obj.nFrames
        % read the track file for this frame
        
        data        = readmatrix(paths{f}, 'NumHeaderLines',3);
        pos_t{f}    = data(:, 1:3)'* 1e-3;  % 3,N position matrix for this frame
        id_t{f}     = data(:, 4)';          % 1,N track identifiers for this frame
    end

    %% find number of unique tracks across all frames
    % complete list of unique particle IDs across all frames
    id          = id_t{1};
    for f = 2 : obj.nFrames
        id      = union(id, id_t{f}, 'sorted');
    end
    obj.nTracks = length(id);

    %% compose tracks
    tracks      = cell(1, obj.nTracks);
    for n = 1 : obj.nTracks
        where     = cellfun(@(x) find(x == id(n), 1), id_t, 'UniformOutput', false);
        isthere   = cellfun(@(x) ~isempty(x), where);
        t         = time(isthere);
        pos       = cellfun(@(p, w) p(:, w), pos_t(isthere), where(isthere), 'UniformOutput', false);
        tracks{n} = struct('time', t, ...
            'timestep', find(isthere), ...
            'length', length(t), ...
            'position', pos, ...
            'intensity', ones(1, length(t)), ...
            'track_id', n);
    end
    obj.tracks = tracks;
classdef TrackSet < handle
    % TrackSet is a class that represents a set of tracks and their associated metadata.
    % it provides functionality to:
    %   - import tracks from DaViS
    %   - apply scaling and transformation to tracks
    %   - differentiate tracks using polynomial or spline fitting

    properties
        tracks      (1,:) struct        % struct array of tracks
        metadata    (1,1) struct        % struct containing metadata about the track set
        position    (1,:) cell = {}     % 1,nFrames cell array of 3,M position matrices for each track
        velocity    (1,:) cell = {}     % 1,nFrames cell array of 3,M velocity matrices for each track
        acceleration(1,:) cell = {}     % 1,nFrames cell array of 3,M acceleration matrices for each track
        id          (1,:) cell = {}     % 1,nFrames cell array of track identifiers, 1,M 

        % bounds and scaling information
        nTracks     (1,1) double = 0    % number of tracks in the set
        nFrames     (1,1) double = 0    % number of frames in the recording
        frameRate   (1,1) double = 0    % frame rate of the recording
        time        (1,:) double = []   % 1,nFrames array of time axis for the recording
        bounds      (2,3) double = [0 0 0; 1 1 1] % 2,3 array of bounds (in physical units) on the measurement domain
    end

    methods
        function obj = TrackSet(tracks, metadata)
            % default constructor for TrackSet class
            arguments
                tracks      (1,:) struct = struct('id', {}, 'position', {}, 'time', {}, 'timestep', {}, 'length', {})
                metadata    (1,1) struct = struct();
            end

            % assign the input tracks and metadata to the object properties
            obj.tracks      = tracks;
            obj.metadata    = metadata;
            obj.nTracks     = length(tracks);

            % compute the time axis for the recording
            time            = [];
            for i = 1:obj.nTracks
                time        = union(time, tracks(i).time);
            end
            obj.time        = time;
            obj.nFrames     = length(obj.time);
            if ~isempty(time)
                obj.frameRate   = 1 ./ mean(diff(obj.time));
            end
        end
    end
end
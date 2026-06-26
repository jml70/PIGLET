function [A, notA] = partition(obj, isInA)
    % Partition the tracks into two sets, A and notA, based on the logical array isInA.
    %
    % Inputs:
    %   obj - The TrackSet object containing the tracks to be partitioned.
    %   isInA - A logical array indicating which tracks belong to set A.
    %
    % Outputs:
    %   A       - The TrackSet object containing the tracks that belong to set A.
    %   notA    - The TrackSet object containing the tracks that do not belong to set A.
    arguments
        obj     (1,1)   TrackSet
        isInA   (1,:)   logical
    end
    %% Validate the input
    if length(isInA) ~= obj.nTracks
        error('The length of isInA must match the number of tracks in the TrackSet.');
    end

    %% Create the two new TrackSet objects
    A               = TrackSet(obj.tracks( isInA), obj.metadata);
    notA            = TrackSet(obj.tracks(~isInA), obj.metadata);
    
    %% copy the main properties to the new TrackSet objects
    A.position      = {};
    A.velocity      = {};
    A.acceleration  = {};
    A.id            = {};
    A.nTracks       = sum(isInA);
    A.nFrames       = obj.nFrames;
    A.frameRate     = obj.frameRate;
    A.time          = obj.time;
    A.bounds        = obj.bounds;

    notA.position   = {};
    notA.velocity   = {};
    notA.acceleration = {};
    notA.id         = {};
    notA.nTracks    = sum(~isInA);
    notA.nFrames    = obj.nFrames;
    notA.frameRate  = obj.frameRate;
    notA.time       = obj.time;
    notA.bounds     = obj.bounds;

function importDavis(obj, src_dir)
    %% import using lvpyio wrapper
    % make sure DaViSImporter.py is on the path used by python interpreter
    this_directory      = fileparts(mfilename("fullpath"));
    if count(py.sys.path, this_directory) == 0
        insert(py.sys.path, int32(0), this_directory);
    end
    % run wrapper
    pyrun('import DaViSImporter');
    [tracks, metadata] = pyrun('tracks, metadata = DaViSImporter.importTrackSet(src)', ...
        ["tracks", "metadata"], ...
        src=src_dir);

    %% convert metadata to MATLAB data structure
    metadata            = struct(metadata);  
    metadata.Units      = string(metadata.Units);       % 1,1 string of unit for x voxel scale
    metadata.Bounds     = double(metadata.Bounds);      % 2,3 array of bounds of the measurement domain, in physical units
    metadata.VoxelBounds= double(metadata.VoxelBounds); % 2,3 array of bounds of the measurement domain, in voxel units   
    metadata.VoxelScaleX= double(metadata.VoxelScaleX); % 1,2 array of slope and offset for x voxel scale
    metadata.VoxelScaleY= double(metadata.VoxelScaleY); % 1,2 array of slope and offset for y voxel scale
    metadata.VoxelScaleZ= double(metadata.VoxelScaleZ); % 1,2 array of slope and offset for z voxel scale
    metadata.IntensityScale = double(metadata.IntensityScale); % 1,2 array of slope and offset for intensity scale
    metadata.Time       = double(metadata.Time); % 1,N array of time points the recording
    metadata.TypeID     = double(metadata.TypeID); % 1,1 integer identifier of the type of track data
    % TypeID values:
    % 1 - Time resolved
    % 2 - Double Pulse
    % 4 - Four pulse
    metadata.TrackCount = double(metadata.TrackCount); % 1,1 number of tracks in the recording
    % read attributes dictionary
    % all attributes are stored as strings
    metadata.Attributes = struct(metadata.Attributes);
    names    = fieldnames(metadata.Attributes);
    n_fields = length(names);
    for n = 1 : n_fields
        fn   = names{n};
        metadata.Attributes.(fn) = string(metadata.Attributes.(fn));
    end
    obj.metadata    = metadata;

    % set bounds and other information
    obj.bounds      = metadata.Bounds;
    obj.nTracks     = metadata.TrackCount;
    obj.nFrames     = length(metadata.Time);
    obj.time        = metadata.Time;
    obj.frameRate   = 1 / min(diff(obj.time));

    %% convert tracks to MATLAB data structure
    tracks          = cell(tracks);
    n_tracks        = length(tracks);
    for it = 1 : n_tracks
        t           = struct(tracks{it});
        t.track_id  = double(t.track_id)+1;     % 1,1 unity-based index identifier of track
        t.length    = double(t.length);         % 1,1 number of time points in track
        t.timestep  = double(t.timestep)+1;     % 1,1 unity-based index of time point in track, relative to start of recording
        t.time      = double(t.time);           % 1,N time of each time point in track, relative to start of recording
        t.position  = double(t.position);       % 3,N position of each particle in track, world units
        t.intensity = double(t.intensity);      % 1,N intensity of each particle in track
        tracks{it}  = t;
    end
    obj.tracks      = cell2mat(tracks);
end
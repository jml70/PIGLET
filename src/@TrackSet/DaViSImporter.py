import numpy as np
import lvpyio as lv
import re

def scaleBound(bound, scale):
    bound_mm = np.array(bound)
    bound_mm[:,0]= bound_mm[:,0]*scale.x.slope + scale.x.offset
    bound_mm[:,1]= bound_mm[:,1]*scale.y.slope + scale.y.offset
    bound_mm[:,2]= bound_mm[:,2]*scale.z.slope + scale.z.offset
    bound_mm = np.sort(bound_mm, axis=0) # ensure strict ascending
    return bound_mm

def importTrackSet(source_path):
    # importTrackSet(src):
    #
    # Input:
    #   source_path     path to source directory containing tracks
    # Output:
    #   a dictionary containing the following fields:
    #   #   'times'         time of each timestep
    #   #   'tracks'        list of tracks, each track is a list of particles
    #   #   'bounds'        bounds of the domain

    ## load 
    trdata          = lv.read_particles(source_path)
    
    ## get information about tracks
    time            = trdata.times()
    tracks          = trdata.tracks()
    n_tracks        = trdata.track_count
    scale           = trdata.scales
    bounds          = trdata.bounds
    track_length    = np.array([len(tracks[t].particles) for t in range(n_tracks)])

    ## load tracks into array of dictionaries
    # each track dictionary contains the following fields:
    #   'track_id'      unique track identifier
    #   'length'        number of particles in the track
    #   'timestep'      array of time step indices for each particle in the track
    #   'time'          array of time values for each particle in the track
    #   'position'      array of particle positions (3 x length)
    #   'intensity'     array of particle intensities
    track_dict      = [None] * n_tracks
    for tidx in range(n_tracks):
        t           = tracks[tidx]
        track_dict[tidx] = {}
        track_dict[tidx]['track_id'] = tidx
        track_dict[tidx]['length']   = len(t.particles)
        track_dict[tidx]['timestep'] = np.arange(track_length[tidx], dtype=np.int64) \
                                     + t.start
        track_dict[tidx]['time']     = time[track_dict[tidx]['timestep']]
        # gather position data 
        x_vx        = t.particles['x']
        y_vx        = t.particles['y']
        z_vx        = t.particles['z']
        intensity   = t.particles['intensity']
        # apply scaling to physical units
        x_mm        = x_vx*scale.x.slope + scale.x.offset
        y_mm        = y_vx*scale.y.slope + scale.y.offset
        z_mm        = z_vx*scale.z.slope + scale.z.offset
        intensity   = intensity*scale.i.slope + scale.i.offset

        track_dict[tidx]['position']    = np.array([x_mm, y_mm, z_mm], dtype=np.float64)
        track_dict[tidx]['intensity']   = intensity
    
    ## store metadata about the tracks
    metadata = {}
    metadata['VoxelBounds'] = np.array(bounds, dtype=np.float64)
    metadata['VoxelScaleX'] = np.array([scale.x.slope, scale.x.offset], dtype=np.float64)
    metadata['VoxelScaleY'] = np.array([scale.y.slope, scale.y.offset], dtype=np.float64)
    metadata['VoxelScaleZ'] = np.array([scale.z.slope, scale.z.offset], dtype=np.float64)
    metadata['Bounds']      = scaleBound(bounds, scale)
    metadata['Units']       = scale.x.unit
    metadata['IntensityScale'] = np.array([scale.i.slope, scale.i.offset], dtype=np.float64)
    metadata['Time']        = np.array(time, dtype=np.float64)
    metadata['TypeID']      = trdata.type_id.value
    metadata['TrackCount']  = n_tracks
    
    # clean up keys in attributes dictionary to be compatible with MATLAB
    metadata['Attributes']  = {}
    for key in trdata.attributes.keys():
        safekey = key
        # remove leading underscores or digits to ensure valid MATLAB field names
        safekey = re.sub(r'^[^a-zA-Z]+', '', safekey)
        # replace non-alphanumeric characters with underscores
        safekey = re.sub(r'[^a-zA-Z0-9_]', '_', safekey)  
        metadata['Attributes'][safekey] = trdata.attributes[key]

    return track_dict, metadata

if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print('Usage: python DaViSImporter.py <source_path>')
        sys.exit(1)

    source_path = sys.argv[1]
    print(f'Loading {source_path}')
    
    track_dict, metadata = importTrackSet(source_path)
    print(track_dict)
    print(metadata)
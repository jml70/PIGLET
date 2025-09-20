import numpy as np
import lvpyio as lv
import scipy.io as sio


def permuteYXZ(particles):
    # permute (X,Y,Z) -> (Y,X,Z)
    x = particles['x'].copy()
    y = particles['y'].copy()
    z = particles['z'].copy()
    particles['x'] = y
    particles['y'] = x
    particles['z'] = z
    return particles

def buildTracksFromParticlePairs(particles0, particles1):
    # Input:
    #   particles0      set of particles corresponding to first time step
    #   particles1      corresponding particles at second time step
    n_tracks = len(particles0)
    assert n_tracks == len(particles1), 'particle sets should be same size'
    tracks = []
    for n in range(n_tracks):
        tdata = np.array([particles0[n].copy(), particles1[n].copy()], dtype=lv.particle_t)
        track = lv.Track(start=0, particles=tdata)
        tracks.append(track)
    return tracks

def shiftPosition(particle, origin):
    pcopy       = particle.copy()
    pcopy['x']  = particle['x'] - origin[0]
    pcopy['y']  = particle['y'] - origin[1]
    pcopy['z']  = particle['z'] - origin[2]
    return pcopy

def scalePosition(particle, scale):
    n_p     = len(particle)
    pos     = np.zeros((3,n_p))
    pos[0,:]= particle['x']*scale.x.slope + scale.x.offset
    pos[1,:]= particle['y']*scale.y.slope + scale.y.offset
    pos[2,:]= particle['z']*scale.z.slope + scale.z.offset
    return pos
    #inten   = particle['i']*scale.i.slope + scale.i.offset
    #return pos, inten

def scaleBound(bound, scale):
    bound_mm = np.array(bound)
    bound_mm[:,0]= bound_mm[:,0]*scale.x.slope + scale.x.offset
    bound_mm[:,1]= bound_mm[:,1]*scale.y.slope + scale.y.offset
    bound_mm[:,2]= bound_mm[:,2]*scale.z.slope + scale.z.offset
    bound_mm = np.sort(bound_mm, axis=0) # ensure strict ascending
    return bound_mm

def isOutOfBound(particle, bound):
    oob     = (particle['x'] < bound[0][0]) \
            | (particle['x'] > bound[1][0]) \
            | (particle['y'] < bound[0][1]) \
            | (particle['y'] > bound[1][1]) \
            | (particle['z'] < bound[0][2]) \
            | (particle['z'] > bound[1][2])
    return oob

def partitionTrackSet(source_path, output_path, timestep0, f_crossval, new_bound=None):
    # partitionTrackSet(src, dst, timestep):
    #
    # Input:
    #   source_path     path to source directory containing tracks
    #   output_path     path to export training data for GP model
    #   timestep        index of first timestep to export

    ## load 
    print(f'Loading {source_path}')
    trdata          = lv.read_particles(source_path)
    print('   %d tracks total over %d time steps' % (trdata.track_count, len(trdata)))

    ## get tracks at this timestep
    time            = trdata.times()
    timestep1       = timestep0+1
    dt              = time[timestep1] - time[timestep0]
    track_id_t0     = trdata[timestep0].particles['track_id']
    track_id_t1     = trdata[timestep1].particles['track_id']
    particle0       = trdata[timestep0].particles['particle']
    particle1       = trdata[timestep1].particles['particle']
    print('   %d tracks at t0' % len(track_id_t0))
    print('   %d tracks at t1' % len(track_id_t1))

    ## define new bounds
    if new_bound is None:
        new_bound = trdata.bounds

    ## identify tracks which are too short
    tracks          = trdata.tracks()
    n_tracks        = trdata.track_count
    track_length    = np.array([len(tracks[t].particles) for t in range(n_tracks)])
    min_length      = 0 # minimum length of track
    short0          = track_length[track_id_t0] < min_length
    short1          = track_length[track_id_t1] < min_length
    print('   %d are too short at t0' % np.count_nonzero(short0))
    print('   %d are too short at t1' % np.count_nonzero(short1))

    ## identify tracks outside of updated bounds
    oob0            = isOutOfBound(particle0, new_bound)
    oob1            = isOutOfBound(particle1, new_bound)
    print('   %d out of bounds at t0' % np.count_nonzero(oob0))
    print('   %d out of bounds at t1' % np.count_nonzero(oob1))

    ## eliminate tracks which are out of bounds or are too short
    accept0         = ~oob0 & ~short0
    accept1         = ~oob1 & ~short1
    particle0       = particle0[accept0]
    particle1       = particle1[accept1]
    track_id_t0     = track_id_t0[accept0]
    track_id_t1     = track_id_t1[accept1]
    
    ## find tracks which are available at both timesteps
    track_id_t01, ind0, ind1 = np.intersect1d(track_id_t0, track_id_t1, return_indices=True)
    particle0       = particle0[ind0].copy()
    particle1       = particle1[ind1].copy()
    n_tracks        = len(track_id_t01)
    print('   %d tracks in both' % n_tracks)

    ## permute coordinate system
    particle0       = permuteYXZ(particle0)
    particle1       = permuteYXZ(particle1)
    old_scale       = trdata.scales
    old_bound       = new_bound
    new_scale       = lv.Scales(x=old_scale.y, y=old_scale.x, z=old_scale.z, i=old_scale.i)
    new_scale.x.description = 'X'
    new_scale.y.description = 'Y'
    new_scale.z.description = 'Z'
    new_bound       = np.array(old_bound)[:,[1,0,2]]# y,x,z

    # fix the offsets so that origin is centered on middle of prism
    new_scale.x.offset += 0
    new_scale.y.offset += 295 # shift origin
    new_scale.z.offset += 0
    #new_scale.x.offset = -new_bound[1,0]*new_scale.x.slope
    #new_scale.y.offset = -new_bound[0,1]*new_scale.y.slope
    #new_scale.z.offset = -new_bound[0,2]*new_scale.z.slope

    ## randomly partition into training and cross-validation tracks
    np.random.seed(0) # we want random, but predictably random
    b_cross0        = np.random.rand(trdata.track_count) < f_crossval 
    b_cross         = b_cross0[track_id_t01]
    b_train         = ~b_cross
    n_train         = np.count_nonzero(b_train)
    n_cross         = np.count_nonzero(b_cross)
    train0          = particle0[b_train].copy()
    train1          = particle1[b_train].copy()
    cross0          = particle0[b_cross].copy()
    cross1          = particle1[b_cross].copy()
    print(f'   partitioned into {n_train} training data and {n_cross} cross validation data')
    
    ## write training track set to file
    tracks_train    = buildTracksFromParticlePairs(train0, train1)
    print(f'   writing {n_train} tracks to')
    print(f'      {output_path}')     
    pdict           = { 'times'  : np.array([(0, dt)]), \
                        'tracks' : tracks_train, \
                        'bounds' : new_bound, \
                        'scales' : new_scale}
    lv.write_particles(pdict, output_path)

    ## get position and velocity from finite difference
    new_bound_mm        = scaleBound(new_bound, new_scale)
    train_pos           = 0.5 * (scalePosition(train1, new_scale) + scalePosition(train0, new_scale))
    train_vel           =       (scalePosition(train1, new_scale) - scalePosition(train0, new_scale)) / dt
    cross_pos           = 0.5 * (scalePosition(cross1, new_scale) + scalePosition(cross0, new_scale))
    cross_vel           =       (scalePosition(cross1, new_scale) - scalePosition(cross0, new_scale)) / dt
    
    ## export to MATLAB format
    mat_file            = f'{output_path}.mat'
    mdict               = {}
    # source of data
    mdict['src_dir']    = source_path
    mdict['f_crossval'] = f_crossval
    # domain size
    new_bound           = np.array(new_bound, dtype=np.float64)
    mdict['domain_lim_vx']=new_bound
    mdict['domain_lim'] = new_bound_mm
    mdict['domain_vx']  = new_bound[1,:] - new_bound[0,:]
    mdict['domain']     = new_bound_mm[1,:] - new_bound_mm[0,:]
    # time
    mdict['tstep0']     = float(timestep0)
    mdict['t0']         = float(time[timestep0])
    mdict['tstep']      = np.array([timestep0, timestep1], dtype=np.float64)
    mdict['t']          = time[[timestep0,timestep1]]
    mdict['dt']         = dt
    # training data set
    mdict['xp']         = np.empty((1,1), dtype=object)
    mdict['xp'][0,0]    = train_pos.astype(np.float64)
    mdict['up']         = np.empty((1,1), dtype=object)
    mdict['up'][0,0]    = train_vel.astype(np.float64)
    mdict['id']         = track_id_t01[b_train].astype(np.float64)
    mdict['np']         = float(n_train)
    # cross-validation data set
    mdict['xp_ref']     = np.empty((1,1), dtype=object)
    mdict['xp_ref'][0,0]= cross_pos.astype(np.float64)
    mdict['up_ref']     = np.empty((1,1), dtype=object)
    mdict['up_ref'][0,0]= cross_vel.astype(np.float64)
    mdict['np_ref']     = float(n_cross)
    mdict['id_ref']     = track_id_t01[b_cross].astype(np.float64)
    sio.savemat(mat_file, mdict, oned_as='row')
    
def main():
    ## input parameters
    f_cross_val = 0.1 # fraction of tracks to retain for cross-validation
    src_dir     = '/mnt/l/ptvdata/SquarePrism/ShakeTheBox tr 25x1000 Part 1/'
    src_pat     = '%s/loop=%d'
    src_range   = range(1,121)
    dst_dir     = '/mnt/l/ptvdata/SquarePrism/ds90_tstep18/'
    dst_pat     = '%s/t%05d'
    timestep0   = 18 # zero-based index of first timestep to export
    new_bound   = ((96.0, 96.0, -352.0), (2016.0, 1296.0, 128.0))

    ## iterate
    for src_ind in src_range:
        source_path = src_pat % (src_dir, src_ind)
        output_path = dst_pat % (dst_dir, src_ind)
        partitionTrackSet(source_path, output_path, timestep0, f_cross_val, new_bound)


if __name__ == "__main__":
    main()

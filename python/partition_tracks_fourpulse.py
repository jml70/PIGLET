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

def buildTracksFromParticles(particles):
    # Input:
    #   particles       list of particle arrays at each pulse, each of shape (n_tracks,)
    n_tracks = len(particles[0])
    n_tstep  = len(particles)
    for pulse in range(1,n_tstep):
        assert len(particles[pulse]) == n_tracks, 'particle sets should be same size'
        
    tracks = []
    for n in range(n_tracks):
        tdata = [particles[pulse][n].copy() for pulse in range(n_tstep)]
        tdata = np.array(tdata, dtype=lv.particle_t)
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

     ## define new bounds
    if new_bound is None:
        new_bound = trdata.bounds

    ## get information about tracks
    time            = trdata.times()
    tracks          = trdata.tracks()
    n_tracks        = trdata.track_count
    track_length    = np.array([len(tracks[t].particles) for t in range(n_tracks)])
    min_length      = 0 # minimum length of track
    dt              = time[timestep0+1] - time[timestep0]

    ## randomly partition into training and cross-validation tracks
    np.random.seed(0) # we want random, but predictably random
    b_cross         = np.random.rand(n_tracks) < f_crossval 
    b_train         = ~b_cross

    ## define pulse pattern
    # 2:1:2 pattern with 4 pulses per sequence
    # pulse_offset    = np.array([0, 2, 3, 5], dtype=int) # offset of each pulse from first pulse (in time steps)
    # 1:1:1 pattern with 4 pulses per sequence
    pulse_offset    = np.array([0, 1, 2, 3], dtype=int)     # offset of each pulse from first pulse (in time steps)
    t_pulse         = time[timestep0+pulse_offset].copy()   # time of each pulse
    t0              = np.mean(t_pulse)                      # time to evaluate fit at
    print(f'   pulse pattern: {pulse_offset} time steps, {t_pulse*1000} ms')

    ## build list of tracks at each timestep
    track_id_list       = [None] * 4
    for pulse in range(0,4):
        ## get tracks at this timestep
        timestep        = int(timestep0 + pulse_offset[pulse])
        track_id_t      = trdata[timestep].particles['track_id']
        particle_t      = trdata[timestep].particles['particle']
        
        ## identify tracks which are too short
        short           = track_length[track_id_t] < min_length
        
        ## identify tracks which are out of bounds
        oob             = isOutOfBound(particle_t, new_bound)

        ## eliminate tracks which are out of bounds or are too short
        accept          = ~oob & ~short
        particle_t      = particle_t[accept]
        track_id_t      = track_id_t[accept]
        track_id_list[pulse] = track_id_t
        print('      accpeted %d/%d tracks at t=%d (%d short, %d out of bounds)' % \
            (np.count_nonzero(accept), len(track_id_t), timestep, np.count_nonzero(short), np.count_nonzero(oob)))
    

    ## find tracks which are available at all timesteps
    track_id        = track_id_list[0]
    for pulse in range(1,4):
        track_id = np.intersect1d(track_id, track_id_list[pulse])
    n_tracks        = len(track_id)
    track_id.sort() # must be sorted for indexing into particle arrays
    print('   %d tracks in all four time steps' % n_tracks)

    ## create copy of particle positions
    particle_list   = [None] * 4
    for pulse in range(0,4):
        ## get tracks at this timestep
        timestep    = int(timestep0 + pulse_offset[pulse])
        particle_t  = trdata[timestep].particles['particle']
        track_id_t  = trdata[timestep].particles['track_id']
        assert np.all(track_id_t[:-1] < track_id_t[1:]), 'track_id must be sorted monotonic increasing'
        particle_t  = particle_t[np.isin(track_id_t, track_id)].copy()

        ## store
        particle_list[pulse] = particle_t

    ## permute coordinate system and define new bounds and scales
    for pulse in range(0,4):
        particle_list[pulse] = permuteYXZ(particle_list[pulse])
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

    ## partition into training and cross-validation sets
    b_train         = b_train[track_id]
    b_cross         = b_cross[track_id]
    n_train         = np.count_nonzero(b_train)
    n_cross         = np.count_nonzero(b_cross)
    particles_train = [None] * 4
    particles_cross = [None] * 4
    track_id_train  = track_id[b_train]
    track_id_cross  = track_id[b_cross]
    for pulse in range(0,4):
        particles_train[pulse] = particle_list[pulse][b_train].copy()
        particles_cross[pulse] = particle_list[pulse][b_cross].copy()
    print(f'   partitioned into {n_train} training data and {n_cross} cross validation data')
    
    ## write training track set to file
    tracks_train    = buildTracksFromParticles(particles_train)
    print(f'   writing {n_train} tracks to')
    print(f'      {output_path}')     
    pdict           = { 'times'  : t_pulse - t_pulse[0], \
                        'tracks' : tracks_train, \
                        'bounds' : new_bound, \
                        'scales' : new_scale}
    lv.write_particles(pdict, output_path)

    ## rescale particle positions to physical units
    new_bound_mm        = scaleBound(new_bound, new_scale)
    for pulse in range(0,4):
        particles_train[pulse] = scalePosition(particles_train[pulse], new_scale)
        particles_cross[pulse] = scalePosition(particles_cross[pulse], new_scale)

    ## get position and velocity from finite difference
    train_pos           = 0
    train_vel           = 0
    train_acc           = 0
    cross_pos           = 0
    cross_vel           = 0
    cross_acc           = 0
    for pulse in range(0,4):
        # fit second order polynomial to each track and evaluate at t0
        delta           = np.zeros((4,))
        delta[pulse]    = 1
        p_fit           = np.polyfit(t_pulse, delta, deg=2)
        v_fit           = np.polyder(p_fit, m=1)
        a_fit           = np.polyder(p_fit, m=2)
        pos_stencil     = np.polyval(p_fit, t0)
        vel_stencil     = np.polyval(v_fit, t0)
        acc_stencil     = np.polyval(a_fit, t0)
        print(f'   pulse {pulse}: pos stencil = {pos_stencil}, vel stencil = {vel_stencil}, acc stencil = {acc_stencil}')
        # accumulate position, velocity, and acceleration
        train_pos       += pos_stencil * particles_train[pulse]
        train_vel       += vel_stencil * particles_train[pulse]
        train_acc       += acc_stencil * particles_train[pulse]
        cross_pos       += pos_stencil * particles_cross[pulse]
        cross_vel       += vel_stencil * particles_cross[pulse]
        cross_acc       += acc_stencil * particles_cross[pulse]

    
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
    mdict['t0']         = float(t0)
    mdict['tstep']      = np.array(timestep0 + pulse_offset, dtype=np.float64)
    mdict['t']          = np.array(t_pulse, dtype=np.float64)
    mdict['dt']         = float(dt)
    # training data set
    mdict['xp']         = np.empty((1,1), dtype=object)
    mdict['xp'][0,0]    = train_pos.astype(np.float64)
    mdict['up']         = np.empty((1,1), dtype=object)
    mdict['up'][0,0]    = train_vel.astype(np.float64)
    mdict['ap']         = np.empty((1,1), dtype=object)
    mdict['ap'][0,0]    = train_acc.astype(np.float64)
    mdict['id']         = track_id_train.astype(np.float64)
    mdict['np']         = float(n_train)
    # cross-validation data set
    mdict['xp_ref']     = np.empty((1,1), dtype=object)
    mdict['xp_ref'][0,0]= cross_pos.astype(np.float64)
    mdict['up_ref']     = np.empty((1,1), dtype=object)
    mdict['up_ref'][0,0]= cross_vel.astype(np.float64)
    mdict['ap_ref']     = np.empty((1,1), dtype=object)
    mdict['ap_ref'][0,0]= cross_acc.astype(np.float64)
    mdict['np_ref']     = float(n_cross)
    mdict['id_ref']     = track_id_cross.astype(np.float64)
    sio.savemat(mat_file, mdict, oned_as='row')
    
def main():
    ## input parameters
    f_cross_val = 0.9 # fraction of tracks to retain for cross-validation
    src_dir     = '/mnt/l/ptvdata/SquarePrism/ShakeTheBox tr 25x1000 Part 1/'
    src_pat     = '%s/loop=%d'
    src_range   = range(1,129)
    dst_dir     = '/mnt/l/ptvdata/SquarePrism/DS10_FP11/'
    dst_pat     = '%s/t%05d'
    timestep0   = 11 #10 # zero-based index of first timestep to export
    new_bound   = ((96.0, 96.0, -352.0), (2016.0, 1296.0, 128.0))

    ## iterate
    for src_ind in src_range:
        source_path = src_pat % (src_dir, src_ind)
        output_path = dst_pat % (dst_dir, src_ind)
        partitionTrackSet(source_path, output_path, timestep0, f_cross_val, new_bound)


if __name__ == "__main__":
    main()

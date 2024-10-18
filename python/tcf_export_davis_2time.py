import lvpyio as lv
import numpy as np
import scipy as sp
import scipy.io as sio
import os

## define input parameters for conversion
#src_dir     = r'/mnt/l/turtle/p512/'
#src_pat     = '%s/downsample%dx/t%06d/s%04d-noise1.mat'
#src_tstep   = np.array([16352])
#dsfactor    = 32
#src_nvol    = 512
#dns_to_vx   = 32.0*512.0/(2.0*np.pi) # scale factor between DNS and voxel units
#dst_dir     = src_dir
#dst_pat     = '%s/downsample%dx/t%06d/noise1/s%04d'

src_dir     = r'/mnt/l/shenfun/Re180/'
src_pat     = '%s/downsample%dx/t%06d/s%04d-noise1.mat'
src_tstep   = np.array([50000])
dsfactor    = 1
src_nvol    = 72
dns_to_vx   = 32.0*192.0/(2.0*np.pi) # scale factor between DNS and voxel units
dst_pat     = '%s/downsample%dx/t%06d/noise1/s%04d'
dst_dir     = src_dir

def export_track(cloud, davis_file):
    # export point cloud from MATLAB format to Davis 
    xp_t        = cloud['xp'][0,:]      # n_t cell array of 3d position
    domain      = cloud['domain_lim']   # (2,3) array containing bounds
    dns_to_vx   = cloud['scalefactor']  # scale factor between DNS and voxel units
    vx_to_dns   = 1.0 / dns_to_vx
    domain_vx   = domain * dns_to_vx # bounds, in voxel units
    dt          = cloud['t'][0,0]/cloud['tstep'][0,0] # timestep for source simulation 
    print(domain)
    ## build particle tracks
    tracks      = []
    t           = cloud['t'][0,:]
    n_t         = len(t)
    assert len(t) == 2, 'tracks should be two time steps long'
    assert len(t) == len(xp_t), 'expected t and xp_t to be same size'
    n_tracks    = xp_t[0].shape[1]

    print('building %d particle tracks' % (n_tracks,))
    tracks = []
    for n in range(n_tracks):
        tdata       = np.zeros((n_t,), dtype=lv.particle_t)
        for it in range(n_t):
            assert xp_t[it].shape[1] == n_tracks, f'expected xp_t[{it}] to be size [3,{n_tracks}]'
            tdata['x'][it]  = max(domain[0,0], min(domain[1,0], xp_t[it][0,n]))*dns_to_vx
            tdata['y'][it]  = max(domain[0,1], min(domain[1,1], xp_t[it][1,n]))*dns_to_vx
            tdata['z'][it]  = max(domain[0,2], min(domain[1,2], xp_t[it][2,n]))*dns_to_vx
        tdata['intensity'] = 1.0
        track       = lv.Track(0, tdata)
        tracks.append(track)

    # lv.write_particles throws an error if times < 0
    times  = np.array([(0, t[1] - t[0])])
    
    scale           = lv.Scales(x=lv.Scale(vx_to_dns, 0, "m", "X"), \
                                y=lv.Scale(vx_to_dns, 0, "m", "Y"), \
                                z=lv.Scale(vx_to_dns, 0, "m", "Z"), \
                                i=lv.Scale(1, 0, '', ''))
    
    pdict           = { 'times' : times, \
                        'tracks' : tracks, \
                        'bounds' : domain_vx.tolist(), \
                        'scales' : scale}
    lv.write_particles(pdict, davis_file)

def main():
    ## iterate over input data
    for tstep in src_tstep:
        for volumeid in range(1,src_nvol+1):
            src_file    = src_pat % (src_dir, dsfactor, tstep, volumeid)
            dst_file    = dst_pat % (dst_dir, dsfactor, tstep, volumeid)

            print('loading %s' % (src_file,))
            cloud       = sio.loadmat(src_file)
            cloud['scalefactor'] = dns_to_vx

            print('exporting to %s' % (dst_file))
            export_track(cloud, dst_file)
        # end iteration over volume
    # end iteration over timestep

if __name__ == "__main__":
    main()
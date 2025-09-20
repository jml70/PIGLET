import numpy as np
import h5py
import matplotlib.pyplot as plt
import pdb

import TurTLE
from TurTLE import DNS, PP

from fields_base import *

import numpy as np
import scipy as sp
import scipy.io as sio
import os
import glob

#### input parameters
# where to find data set
src_dir                 = r'/mnt/l/turtle/p512/'
src_pat                 = '%s/downsample%dx/t%06d/noise0/s%04d-t0-32.mat'
src_tstep               = np.array([8160])
src_range               = range(1,512+1)
dsfactor                = 32
work_dir                = r'/mnt/l/turtle/p512/tmp/'
sim_name                = 'test'
# number of MPI processes to use
nprocesses              = 4
# number of OpenMP threads per MPI process to use
nthreads_per_process    = 2


def main():
    tstep       = src_tstep[0]
    ## iterate 
    for subdomain in src_range:
        ## load from file
        src_file    = src_pat % (src_dir, dsfactor, tstep, subdomain)
        print('loading %s' % (src_file,))
        with h5py.File(src_file, 'a') as mf:
            ## get kriging velocity field 
            dns_dt      = mf['dt'][0,0]
            domain      = mf['domain'][:,0]
            u_t0        = mf[mf['ui_recon_t'][0,0]][()].transpose()
            u_t1        = mf[mf['ui_recon_t'][1,0]][()].transpose()

            ## pad velocity field in x,y,z directions with a symmetric version
            grid_size   = u_t0.shape[:-1]
            u_t0        = np.pad(u_t0, \
                                pad_width=((0,grid_size[0]), (0,grid_size[1]), (0,grid_size[2]), (0,0)), \
                                mode='symmetric')
            u_t1        = np.pad(u_t1, \
                                pad_width=((0,grid_size[0]), (0,grid_size[1]), (0,grid_size[2]), (0,0)), \
                                mode='symmetric')

            ## run DNS
            n_iter      = int((mf['t'][1,0] - mf['t'][0,0]) / dns_dt)
            print('running simulation for %d steps, dt=%f' % (n_iter, dns_dt))
            # factor of two accounts for padding domain
            u_t0_t1     = euler_from_initial_condition(u_t0, 2*domain, dns_dt, n_iter)
            u_t1_t0     = euler_from_initial_condition(u_t1, 2*domain,-dns_dt, n_iter)

            ## cut down to unpadded size
            u_t0_t1     = u_t0_t1[:grid_size[0], :grid_size[1], :grid_size[2], :]
            u_t1_t0     = u_t1_t0[:grid_size[0], :grid_size[1], :grid_size[2], :]

            ## save in HDF5
            if '/ui_sim_t0_t1' in mf.keys():
                mf['/ui_sim_t0_t1'][()] = u_t0_t1.transpose()
            else:
                mf.create_dataset('/ui_sim_t0_t1', data=u_t0_t1.transpose())

            if '/ui_sim_t1_t0' in mf.keys():
                mf['/ui_sim_t1_t0'][()] = u_t1_t0.transpose()
            else:
                mf.create_dataset('/ui_sim_t1_t0', data=u_t1_t0.transpose())
        
# end main

def write_velocity_checkpoint(uphys, checkfile, iteration):
    # write_velocity_checkpoint
    #
    # read physical space representation of velocity field from TurTLE checkpoint file
	#
	# TurTLE checkpoint file format is HDF5 file with complex-valued fields
    # /vorticity/complex/<iter>
    # these are consistent with numpy memoryview of
	# Fourier space representations of 3D vector fields consist of contiguous arrays,
	# with the shape (ny, nz, nx/2+1, 3): ky is the slowest coordinate, kx the fastest;
	# each triplet of 3 complex numbers is then the (x,y,z) components
	#
	# Input:
	#	u0	        np.ndarray  (nx,ny,nz,3)    velocity field
    #   checkfile   str                         location of checkpoint file to write

    # TurTLE convention is real space data ordered as (nz,ny,nx,3)
    # z is the slowest, x fastest, each triplet is x,y,z velocity component
    # see https://turtle.pages.mpcdf.de/turtle/sphinx_html/sphinx_static/overview.html#conventions
    ufour = fft( uphys.transpose((2,1,0,3)) ) # transpose from (x,y,z,3) order to (z,y,x,3) order

    with h5py.File(checkfile, 'w') as data_file:
        data_file.create_group('/velocity')
        grp = data_file.create_group('/velocity/complex')
        grp.create_dataset(
            name='{0}'.format(iteration), \
            data = ufour)
    # end write_velocity_checkpoint


def euler_from_initial_condition(u0_phys, domain, dt, niter):
    ## euler_from_initial_condition
    # given initial condition of velocity field at t = 0
    # evaluate Euler equation at time t1 = dt*niter with TuRTLE NSE solver
    #
    # Input:
    #   u0      np.ndarray  (N1,N2,N3,3)    initial condition of velocity field
    #   domain  np.ndarray  (3,)            domain size in each dimension
    #   dt      float       (1,)            timestep for simulation
    #   niter   int         (1,)            number of timesteps to simulate
    # Output:
    #   u1      np.ndarray  (N1,N2,N3,3)    velocity field at t1

    grid_size = u0_phys.shape[:3]

    # clear working directory
    toclear = glob.glob(f'{work_dir}/{sim_name}*.h5')
    for file in toclear:
        try:
            os.remove(file)
        except:
            pass

    ## rescale velocity for 2*pi domain
    assert domain[0] == domain[1] and domain[1]==domain[2], 'expected domain size to be cube'
    scalefactor= 2. * np.pi / domain[0] 
    u0_phys = u0_phys * scalefactor
    
    ## export velocity field at checkpoint t=0
    checkfile = f'{work_dir}/{sim_name}_checkpoint_0.h5'
    print('creating %s' % (checkfile,))
    write_velocity_checkpoint(u0_phys, checkfile, 0)

    ## generate initial condition
    # create a DNS object
    c0 = DNS()
    # launch the simulation
    c0.launch([
        'NSE', \
        '--simname', sim_name, \
        '--wd', work_dir, \
        '--nx', '{0}'.format(grid_size[0]), \
        '--ny', '{0}'.format(grid_size[1]), \
        '--nz', '{0}'.format(grid_size[2]), \
        '--np', '{0}'.format(nprocesses), \
        '--ntpp', '{0}'.format(nthreads_per_process), \
        '--nu', '0', \
        '--dt', '{0}'.format(dt), \
        '--precision', 'double', \
        '--famplitude', '0', \
        '--forcing_type', 'fixed_energy', \
        '--checkpoints_per_file', '1', \
        '--niter_out', '{0}'.format(niter), \
        '--niter_todo', '{0}'.format(niter), \
        '--niter_stat', '{0}'.format(niter)
    ])
    
    ## read velocity field
    u1_phys = get_velocity(c0, niter)
    u1_phys = u1_phys / scalefactor # account for scale factor
    u1_phys = u1_phys.transpose((2,1,0,3)) # convert from (z,y,x,3) to (x,y,z,3) order
    return u1_phys

if __name__ == '__main__':
    main()


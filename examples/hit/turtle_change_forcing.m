%% input parameters
sim_dir             = 'L:\turtle\p512_decay';
sim_name            = 'p512';
sim_pat             = '%s/%s.h5';

%% change forcing attributes
sim_file=sprintf(sim_pat,sim_dir,sim_name);
h5write(sim_file, '/parameters/forcing_type', "Kolmogorov");
h5write(sim_file, '/parameters/famplitude', 0);
h5write(sim_file, '/parameters/niter_part', int64(4));
h5write(sim_file, '/parameters/niter_part_fine_period', int64(4));
h5write(sim_file, '/parameters/niter_todo', int64(64));
function flow = turtle_parameters(sim_file)
    
    %% read parameters into structure
    info    = h5info(sim_file,'/parameters');
    n_parms =length(info.Datasets);
    parameters=struct();
    for n = 1 : n_parms
        fname = info.Datasets(n).Name;
        parameters.(fname) = h5read(sim_file, sprintf('/parameters/%s', fname));
    end
    
    %% read statistics into structure
    iteration        = double(h5read(sim_file, '/iteration'));
    niter_stat       = double(parameters.niter_stat);
    iter_stat        = 0 : niter_stat : iteration;
    t_stat           = parameters.dt * iter_stat;

    moments          = struct();
    moments.velocity = h5read(sim_file, '/statistics/moments/velocity');
    moments.vorticity= h5read(sim_file, '/statistics/moments/vorticity');
    moments.enstrophy= squeeze(moments.vorticity(4,3,:));
    moments.dissipation= parameters.nu * moments.enstrophy;
    moments.tke      = 0.5 * squeeze(sum(moments.velocity(1:3,3,:),1));
    moments.iter     = iter_stat;
    moments.t        = t_stat;

    %% additional parameters
    flow = struct('moments', moments, 'parameters', parameters);

    flow.iteration=iteration;
    % additional parameters of grid
    flow.N = double(h5read(sim_file, '/parameters/nx'));
    flow.x = (0 : flow.N-1)/flow.N * 2*pi;
    
    flow.nu     = flow.parameters.nu;
    flow.tau_eta= 1/sqrt(flow.moments.enstrophy(end));
    flow.u_prime= sqrt(2/3*flow.moments.tke(end));
    flow.eta    = sqrt(flow.tau_eta*flow.parameters.nu);
    flow.epsilon= flow.moments.enstrophy(end);
end
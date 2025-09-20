makepath;
%% input arguments
if isunix
    profile         = 'Slurm2022b';
    n_workers       = 16;
    cpus_per_task   = 40;
    slurm_partition = 'batch';
    slurm_exclusive = true;
    slurm_walltime  = '30:00:00';
    slurm_args      = sprintf('--time=%s --nodes=%d --ntasks-per-node=1 --cpus-per-task=%d', ...
        slurm_walltime, n_workers, cpus_per_task);
else
    profile         = 'Processes';
    n_workers       = 4;
end

%% create job with a single task
cluster = parcluster(profile);
if isunix
    cluster.NumWorkers = n_workers;
    cluster.NumThreads = cpus_per_task;
    cluster.AdditionalProperties.Partition = slurm_partition;
    cluster.AdditionalProperties.WallTime = slurm_walltime;
    cluster.AdditionalProperties.Exclusive = slurm_exclusive;
    cluster.AdditionalProperties.AdditionalSubmitArgs = slurm_args;
    cluster.JobStorageLocation = '/mainfs/home/jml1g18/matlab/mdcs/';
    %cluster.ClusterMatlabRoot = '/local/software/matlab/2020b/install';
end
%job = cluster.createCommunicatingJob('Type', 'pool', 'NumWorkersRange', n_workers);
%job.createTask(@testspmd, 0, {}, 'CaptureDiary', true);
% Submit the job to the cluster
fprintf('Submitting job...\n');
%submit(job);
job = batch(cluster, @naive_train_wrapper, 0, {}, ...
    'Pool', n_workers-1);

%% Wait for submission to complete
fprintf('Waiting for job to run ...\n')
wait(job, 'running');
while strcmp(job.State, 'running')
    %% display the latest n lines
    clc;
    diary(job);
    pause(5);
end

%% report diary
job.diary();
fprintf('Job completed with state: %s\n', job.State)

% log to file
log_file = sprintf('log/mdcs-%d.out', job.ID);
job.diary(log_file);
fprintf('Saved log to %s\n', log_file);

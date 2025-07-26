makepath;
%% input arguments
if isunix
    profile = 'Slurm2022b';
    n_workers       = 4;
    workers_per_node= 2;
    slurm_args      = '-p batch --time=00:15:00 --exclusive';
    slurm_args      = sprintf('%s --ntasks=%d --ntasks-per-node=%d', ...
        slurm_args, n_workers, workers_per_node);
else
    profile         = 'Processes';
    n_workers       = 4;
end

%% create job with a single task
cluster = parcluster(profile);
if isunix
    cluster.AdditionalProperties.AdditionalSubmitArgs = slurm_args;
end
job = cluster.createCommunicatingJob('Type', 'pool', 'NumWorkersRange', 4);
job.createTask(@naive_train_model, 0, {}, 'CaptureDiary', true);
% Submit the job to the cluster
submit(job);

%% Wait for submission to complete

disp(job.Tasks(1).Diary)
wait(job);

%% report diary

disp(job.Tasks(1).Diary)

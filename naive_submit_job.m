makepath;
%% input arguments
if isunix
    profile = 'Slurm2022b';
    n_workers       = 4;
    workers_per_node= 2;
    slurm_partition = 'batch';
    slurm_exclusive = true;
    slurm_walltime  = '00:10:00';
    slurm_args      = sprintf('--time=%s --nodes=%d --ntasks-per-node=%d', ...
        slurm_walltime, ceil(n_workers/workers_per_node), workers_per_node);
else
    profile         = 'Processes';
    n_workers       = 4;
end

%% create job with a single task
cluster = parcluster(profile);
if isunix
    cluster.AdditionalProperties.Partition = slurm_partition;
    cluster.AdditionalProperties.WallTime = slurm_walltime;
    cluster.AdditionalProperties.Exclusive = slurm_exclusive;
    cluster.AdditionalProperties.AdditionalSubmitArgs = slurm_args;
    cluster.JobStorageLocation = '/mainfs/home/jml1g18/matlab/mcds/';
    cluster.ClusterMatlabRoot = '/local/software/matlab/2020a/install';
end
job = cluster.createCommunicatingJob('Type', 'pool', 'NumWorkersRange', n_workers);
job.createTask(@naive_train_model, 0, {}, 'CaptureDiary', true);
% Submit the job to the cluster
fprintf('Submitting job...\n');
submit(job);

%% Wait for submission to complete
fprintf('Waiting for job to run ...\n')
wait(job, 'running');
while strcmp(job.State, 'running')
    %% display the latest n lines
    n_latest= 80;
    clc;
    latest  = splitlines(job.Tasks(1).Diary);
    n_lines = length(latest);
    latest  = latest(max(n_lines-n_latest+1,1) : n_lines);
    latest  = join(latest, newline);
    disp(latest{1});
    pause(5);
end

%% report diary
diary = job.Tasks(1).Diary;
disp(diary);
fprintf('Job completed with state: %s\n', job.State)
% log to file
log_file = sprintf('log/mdcs-%d.out', job.ID);
fid = fopen(log_file, 'wt');
fwrite(fid, diary);
fclose(fid);
fprintf('Saved log to %s\n', log_file);

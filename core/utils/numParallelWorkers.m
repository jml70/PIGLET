function workers = numParallelWorkers()
    pool    = gcp('nocreate');
    if isempty(pool)
        workers=1;
        return;
    end
    workers = pool.NumWorkers;
end
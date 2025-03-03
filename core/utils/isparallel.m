function ispar = isparallel()
    % check whether code is excuting inside parfor loop
    ispar = parallel.internal.pool.isPoolThreadWorker || ~isempty(getCurrentJob);
end
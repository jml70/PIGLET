function accumulate(obj, other)
    % accumulate   Accumulate training data from another GP object
    % accumulate(obj, other)
    arguments
        obj     (1,1)   HomogeneousGP
        other   (1,1)   HomogeneousGP
    end

    %% check compatibility
    assert(isequal(obj.x1vec, other.x1vec), 'x1vec are not compatible');
    assert(isequal(obj.x2vec, other.x2vec), 'x2vec are not compatible');
    assert(isequal(obj.x3vec, other.x3vec), 'x3vec are not compatible');
    assert(isequal(obj.tau,   other.tau),   'tau are not compatible');

    %% accumulate training data
    % weight training data
    obj.meanWeightSum = obj.meanWeightSum + other.meanWeightSum;
    obj.nWeightSum    = obj.nWeightSum    + other.nWeightSum;
    obj.varWeightSum  = obj.varWeightSum  + other.varWeightSum;
    obj.nWeightVarSum = obj.nWeightVarSum + other.nWeightVarSum;
    % noise training data
    obj.CtY_noise     = obj.CtY_noise     + other.CtY_noise;
    obj.CtC_noise     = obj.CtC_noise     + other.CtC_noise;
    obj.n_train_noise = obj.n_train_noise + other.n_train_noise;
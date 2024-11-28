function addNoiseTrainingData(obj, xp_t, vp_t)
    % addNoiseTrainingData(xp, up, xq, uq)
    % adds training data to build a model of the noise distribution
    %
    % noise model is built from points 
    %   xp_t{m}(:,p)
    % and their associated interpolation error
    %   vp_t{m}(:,p)
    % at times 
    %   m = obj.tau(i) and n = obj.tau(j)
    % where
    %   p = 1..P(m)
    % Input:
    %   xp_t    (1,:)   cell
    %       3D spatial coordinates of P scattered data points
    %       contains (3,P(m)) double arrays of coordinates
    %   up_t    (1,:)   cell
    %       3D velocity data sampled at each point p and lag m
    %           (obj.lags(m), xp_t{m}(:,p))
    arguments
        obj     (1,1)   GPChannelFlowCorrelation
        xp_t    (1,:)   cell
        vp_t    (1,:)   cell
    end
    M       = obj.featureDimension;
    
    if isempty(xp_t) || isempty(vp_t)
        warning('no training data provided');
        return;
    end
    % xp_t must be right size
    assert(size(xp_t,2) == obj.featureDimension, 'xp_t must be a cell vector [1,%d]', M);
    assert(size(vp_t,2) == obj.featureDimension, 'up_t must be a cell vector [1,%d]', M);
    % check elements of xp_t are matrices
    assert(all(cellfun(@(x)ismatrix(x),xp_t)), 'xp_t must be a cell array of 3 x P(m) matrices');
    assert(all(cellfun(@(x)ismatrix(x),vp_t)), 'up_t must be a cell array of 3 x P(m) matrices');
    % check matrices are 3 x ? ...
    assert(all(cellfun(@(x)size(x,1)==3,xp_t)), 'xp_t must be a cell array of 3 x P(m) matrices');
    assert(all(cellfun(@(x)size(x,1)==3,vp_t)), 'up_t must be a cell array of 3 x P(m) matrices');
    % check second dimension of matrices match
    P       = cellfun(@(x) size(x,2), xp_t);
    u_P     = cellfun(@(x) size(x,2), vp_t);
    for m = 1 : M
        assert(u_P(m) == P(m), 'size(up_t{%d}) must match size(xp_t{%d})', m, m);
    end

    %% add training data for noise
    for m = 1 : M
        % implements spatially homogeneous noise model
        obj.CtC_noise   = obj.CtC_noise  + eye(3) * P(m);
        obj.CtY_noise   = obj.CtY_noise  + sum(vp_t{m}.^2, 2);
        obj.n_train_noise = obj.n_train_noise + P(m);
    end
end

function R_dot_w = covarianceInnerProduct(obj, xp_ary, xq_ary, wq_ary, mrange, nrange, options)
    % covarianceInnerProduct(xp, xq, uq)
    %
    % Evaluate the inner product of the covariance tensor R(xp,xq) 
    % with the feature tensor uq
    % Input:
    %   xm      (1,M)   cell array, each entry contains:
    %       [3,P(m)] double: spatial coordinates of P(m) points at time tau(m)
    %   xn      (1,N)   cell array, each entry contains:
    %       [3,Q(n)] double: spatial coordinates of Q(n) points
    %   un      (1,N)   cell array, each entry contains
    %       [3,Q(n),T] double: velocity sampled at each of Q(m) points
    %   m       (1,M)   timestep tau(m) to evaluate
    %   n       (1,N)   timestep tau(n) to evaluate
    % Output:
    %   RQ      (3,P) inner product between R_m(xp,xq) and uq
    arguments
        obj     (1,1)   GPChannelFlowCorrelation
        xp_ary      (1,:)   cell
        xq_ary      (1,:)   cell
        wq_ary      (1,:)   cell
        mrange      (1,1)   double {mustBePositive,mustBeInteger} = find(obj.tau == 0)
        nrange      (1,:)   double {mustBePositive,mustBeInteger} = 1 : obj.featureDimension
        options.Gradient     (1,3)   double {mustBeNonnegative,mustBeInteger} = [0 0 0] % gradient operator to apply d/dx_p
        options.Property    (1,:)   = 'UU'
        options.Approximate (1,1) logical = false
    end
    M   = length(mrange);
    N   = length(nrange);
    grad= options.Gradient;
    property=options.Property;
    approximate=options.Approximate;

    % xp_t must be right size
    assert(size(xp_ary,2) == M, 'xm must be a cell vector [1,%d]', M);
    assert(size(xq_ary,2) == N, 'xn must be a cell vector [1,%d]', N);
    assert(size(wq_ary,2) == N, 'un must be a cell vector [1,%d]', N);
    % check elements of xp_t are matrices
    assert(all(cellfun(@(x)ismatrix(x),xp_ary)), 'xm must be a cell array of 3 x P(m) matrices');
    assert(all(cellfun(@(x)ismatrix(x),xq_ary)), 'xn must be a cell array of 3 x P(m) matrices');
    assert(all(cellfun(@(x)ndims(x)<=3,wq_ary)), 'un must be a cell array of 3 x Q(n) matrices');
    % check matrices are 3 x ? ...
    assert(all(cellfun(@(x)size(x,1)==3,xp_ary)), 'xm must be a cell array of 3 x P(m) matrices');
    assert(all(cellfun(@(x)size(x,1)==3,xq_ary)), 'xn must be a cell array of 3 x P(m) matrices');
    assert(all(cellfun(@(x)size(x,1)==3,wq_ary)), 'un must be a cell array of 3 x P(m) matrices');
    % check second dimension of matrices match
    P       = cellfun(@(x) size(x,2), xp_ary);
    Q       = cellfun(@(x) size(x,2), xq_ary);
    Qu      = cellfun(@(x) size(x,2), wq_ary);
    T       = size(wq_ary{1},3);
    for i = 1 : N
        assert(Qu(i) == Q(i), 'size(un{%d}) must match size(xn{%d})', i, i);
        assert(size(wq_ary{i},3) == T, 'size(un{%d}) must be consistent', i);
    end

    %% sanity check
    if M ~=1 || N ~= 1
        error('covarianceInnerProduct is only implemented for M=N=1');
    end

    %% query feature vector
    xp          = xp_ary{1};% where to query feature (3,P)
    xq          = xq_ary{1};% location of weight data (3,Q)
    wq          = wq_ary{1};% weights (3,Q,T)
    chunksize   = feature('numcores')*16; % maximum size for chunks
    n_chunks    = ceil(T/chunksize);
    R_dot_w     = cell(1,1,n_chunks);
    for t0 = 1 : chunksize : T
        t1          = min(T, t0 + chunksize-1);
        chunk       = ceil(t0/chunksize);
        weights     = obj.featureVector(xq, wq(:,:,t0:t1));
        R_dot_w{1,1,chunk} = obj.evaluateFeatureAt(weights, xp);
    end
    R_dot_w     = cell2mat(R_dot_w);

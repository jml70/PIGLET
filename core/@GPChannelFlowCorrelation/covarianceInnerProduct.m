function R_dot_w = covarianceInnerProduct(obj, xp_ary, xq_ary, wq_ary, mrange, nrange, grad, property)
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
    %       [3,Q(n)] double: velocity sampled at each of Q(m) points
    %   m       (1,M)   timestep tau(m) to evaluate
    %   n       (1,N)   timestep tau(n) to evaluate
    % Output:
    %   RQ      (3,P) inner product between R_m(xp,xq) and uq
    arguments
        obj     (1,1)   GPChannelFlowCorrelation
        xp_ary      (1,:)   cell
        xq_ary      (1,:)   cell
        wq_ary      (1,:)   cell
        mrange  (1,1)   double {mustBePositive,mustBeInteger} = find(obj.tau == 0)
        nrange  (1,:)   double {mustBePositive,mustBeInteger} = 1 : obj.featureDimension
        grad    (1,3)   double {mustBeNonnegative,mustBeInteger} = [0 0 0] % gradient operator to apply d/dx_p
        property(1,:)   = 'UU'
    end
    M   = length(mrange);
    N   = length(nrange);

    % xp_t must be right size
    assert(size(xp_ary,2) == M, 'xm must be a cell vector [1,%d]', M);
    assert(size(xq_ary,2) == N, 'xn must be a cell vector [1,%d]', N);
    assert(size(wq_ary,2) == N, 'un must be a cell vector [1,%d]', N);
    % check elements of xp_t are matrices
    assert(all(cellfun(@(x)ismatrix(x),xp_ary)), 'xm must be a cell array of 3 x P(m) matrices');
    assert(all(cellfun(@(x)ismatrix(x),xq_ary)), 'xn must be a cell array of 3 x P(m) matrices');
    assert(all(cellfun(@(x)ismatrix(x),wq_ary)), 'un must be a cell array of 3 x Q(n) matrices');
    % check matrices are 3 x ? ...
    assert(all(cellfun(@(x)size(x,1)==3,xp_ary)), 'xm must be a cell array of 3 x P(m) matrices');
    assert(all(cellfun(@(x)size(x,1)==3,xq_ary)), 'xn must be a cell array of 3 x P(m) matrices');
    assert(all(cellfun(@(x)size(x,1)==3,wq_ary)), 'un must be a cell array of 3 x P(m) matrices');
    % check second dimension of matrices match
    P       = cellfun(@(x) size(x,2), xp_ary);
    Q       = cellfun(@(x) size(x,2), xq_ary);
    Qu      = cellfun(@(x) size(x,2), wq_ary);
    for i = 1 : N
        assert(Qu(i) == Q(i), 'size(un{%d}) must match size(xn{%d})', i, i);
    end

    %% sanity check
    if M ~=1 || N ~= 1
        error('covarianceInnerProduct is only implemented for M=N=1');
    end

    %% query feature vector
    xp          = xp_ary{1};% where to query feature (3,P)
    xq          = xq_ary{1};% location of weight data (3,Q)
    wq          = wq_ary{1};% weights (3,Q)
    feature     = obj.featureVector(xq, wq);
    R_dot_w     = obj.evaluateFeatureAt(feature, xp);

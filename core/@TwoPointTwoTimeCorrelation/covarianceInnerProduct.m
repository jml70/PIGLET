function R_ip = covarianceInnerProduct(obj, xm, xn, un, mrange, nrange, options)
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
        obj     (1,1)   TwoPointTwoTimeCorrelation
        xm      (1,:)   cell
        xn      (1,:)   cell
        un      (1,:)   cell
        mrange  (1,1)   double {mustBePositive,mustBeInteger} = find(obj.tau == 0)
        nrange  (1,:)   double {mustBePositive,mustBeInteger} = 1 : obj.featureDimension
        options.Gradient    (1,3)   double {mustBeNonnegative,mustBeInteger} = [0 0 0] % gradient operator to apply d/dx_p
        options.Property    (1,:)   = 'UU'
        options.Approximate (1,1) = false
    end
    M   = length(mrange);
    N   = length(nrange);

    % xp_t must be right size
    assert(size(xm,2) == M, 'xm must be a cell vector [1,%d]', M);
    assert(size(xn,2) == N, 'xn must be a cell vector [1,%d]', N);
    assert(size(un,2) == N, 'un must be a cell vector [1,%d]', N);
    % check elements of xp_t are matrices
    assert(all(cellfun(@(x)ismatrix(x),xm)), 'xm must be a cell array of 3 x P(m) matrices');
    assert(all(cellfun(@(x)ismatrix(x),xn)), 'xn must be a cell array of 3 x P(m) matrices');
    assert(all(cellfun(@(x)ismatrix(x),un)), 'un must be a cell array of 3 x Q(n) matrices');
    % check matrices are 3 x ? ...
    assert(all(cellfun(@(x)size(x,1)==3,xm)), 'xm must be a cell array of 3 x P(m) matrices');
    assert(all(cellfun(@(x)size(x,1)==3,xn)), 'xn must be a cell array of 3 x P(m) matrices');
    assert(all(cellfun(@(x)size(x,1)==3,un)), 'un must be a cell array of 3 x P(m) matrices');
    % check second dimension of matrices match
    P       = cellfun(@(x) size(x,2), xm);
    Q       = cellfun(@(x) size(x,2), xn);
    Qu      = cellfun(@(x) size(x,2), un);
    for i = 1 : N
        assert(Qu(i) == Q(i), 'size(un{%d}) must match size(xn{%d})', i, i);
    end

    %% iterate over particles p
    assert(M == 1, 'not implemented for M>1'); % 
    R_ip       = zeros([3 P]);
    for in = 1 : N
        parfor q = 1 : Q(in)
            R_mn        = obj.covarianceTensor(xm{1}, xn{in}(:,q), mrange, nrange(in), ...
                'Approximate', options.Approximate, ...
                'Derivative', [options.Gradient 0 0 0], ...
                'Property', options.Property);
            R_mn_dot_un = sum(R_mn .* shiftdim(un{in}(:,q), -2), [3 4]);
            R_ip        = R_ip + R_mn_dot_un;
        end
    end
end
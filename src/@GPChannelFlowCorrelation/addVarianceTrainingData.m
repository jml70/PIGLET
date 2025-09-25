function addVarianceTrainingData(obj, xp_t, up_t)
    % addVarianceTrainingData(xp, up, xq, uq)
    % adds training data to estimate Reynolds stresses using basis splines
    %
    % correlation is built from points 
    %   xp_t{m}(:,p)
    % and their associated velocity
    %   up_t{m}(:,p)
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
        up_t    (1,:)   cell
    end
    M       = obj.featureDimension;
    
    % xp_t must be right size
    assert(size(xp_t,2) == obj.featureDimension, 'xp_t must be a cell vector [1,%d]', M);
    assert(size(up_t,2) == obj.featureDimension, 'up_t must be a cell vector [1,%d]', M);
    % check elements of xp_t are matrices
    assert(all(cellfun(@(x)ismatrix(x),xp_t)), 'xp_t must be a cell array of 3 x P(m) matrices');
    assert(all(cellfun(@(x)ismatrix(x),up_t)), 'up_t must be a cell array of 3 x P(m) matrices');
    % check matrices are 3 x ? ...
    assert(all(cellfun(@(x)size(x,1)==3,xp_t)), 'xp_t must be a cell array of 3 x P(m) matrices');
    assert(all(cellfun(@(x)size(x,1)==3,up_t)), 'up_t must be a cell array of 3 x P(m) matrices');
    % check second dimension of matrices match
    P       = cellfun(@(x) size(x,2), xp_t);
    u_P     = cellfun(@(x) size(x,2), up_t);
    for m = 1 : M
        assert(u_P(m) == P(m), 'size(up_t{%d}) must match size(xp_t{%d})', m, m);
    end

    %% add training data for Reynolds stresses
    for m = 1 : M
        % get velocity fluctuation from Reynolds decomposition
        uprime          = obj.reynolds(xp_t{m}, up_t{m}, m);
        % get spline interpolation operator along x1' direction only
        Ui              = uprime'; % P(m) x 3 array of velocity
        UiUj            = reshape(Ui, [P(m) 1 3]) .* Ui; % P(m) x 3 x 3 array
        % spline basis functions B0 as P(m) x n_basis(1) array
        B0              = obj.splinebasis(xp_t{m}(1,:), 0);
        % Normal matrix
        obj.CtC_UU      = obj.CtC_UU     + B0.' * B0;
        % reynolds stresses
        obj.CtY_UU      = obj.CtY_UU    + reshape(B0.' * UiUj(:,:), [obj.n_basis(1) 3 3]);
    end
    obj.n_train_UU = obj.n_train_UU + sum(P);
end

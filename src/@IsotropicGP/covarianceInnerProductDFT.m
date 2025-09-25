function R_dot_w = covarianceInnerProductDFT(obj, xp, xq, uq, options)
    % covarianceInnerProduct(xp, xq, uq)
    %
    % Evaluate the inner product of the covariance tensor R(xp,xq) 
    % with the feature tensor uq
    % Input:
    %   xp      [3,P] double: spatial coordinates of P points 
    %   xq      [3,Q] double: spatial coordinates of Q points
    %   uq      [3,Q] double: whitened event sampled at each of Q points
    %           vectorisation over different realisations T are supported
    % Output:
    %   RQ      (3,P) inner product between R(xp,xq) and uq
    arguments
        obj     (1,1)   IsotropicGP
        xp      (3,:)   double
        xq      (3,:)   double
        uq      (3,:,:) double
        options.Gradient    (1,3)   double {mustBeNonnegative,mustBeInteger} = [0 0 0] % gradient operator to apply d/dx_p
        options.Property    (1,:)   = 'UU'
        options.Approximate (1,1) logical = false
    end
    P           = size(xp, 2);
    Q           = size(xq, 2);
    T           = size(uq, 3); % number of realisations
    assert(size(xp,1)==3, 'xq must be a 3 x Q array');
    assert(size(xq,1)==3, 'xp must be a 3 x P array');
    assert(size(uq,2) == P, 'uq must be a 3 x %d array', Q);

    %% find weights
    R_dot_w     = zeros(3, P, T);
    for t = 1 : T
        weights         = obj.weightVector(xq, uq);
        R_dot_w(:,:,t)  = obj.evaluateWeightsAt(weights, xp);
    end
    
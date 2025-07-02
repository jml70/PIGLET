function weights = weightVector(obj, pos, vel, options)
    % feat = weightVector(obj, pos, vel)
    %
    % compute the inner product of the velocity covariance tensor
    % to find a weight vector which can be evaluated with
    % evaluateWeightsAt(X*, W)
    % 
    % Input:
    %   pos         (3,P)   positions of data points
    %   vel         (3,P)   whitened velocity signal
    %   normalised  (1,1)   flag to return unit normalised weights
    %                       (nominally unit variance weights)
    % Output:
    %   weights (3,n_k,n_k,n_k) Fourier coefficients for
    %   evaluateWeightsAt
    arguments
        obj         (1,1)   IsotropicGP
        pos         (3,:)   double
        vel         (3,:)   double
        options.Normalised  (1,1)   logical = false % return 
    end
    P                   = size(pos,2);
    assert(size(pos,1)==3, 'pos must be a 3 x P array');
    assert(isequal(size(vel), [3 P]), 'vel must be a 3 x %d array',P);
    
    %% evaluate weights using nonuniform fourier transform
    N       = obj.n_DFT;
    weights = finufft3grid(vel', pos', [N N N], obj.domain);
    % weights is [N N N 3], permute to [3 1 N N N]
    weights = permute(weights, [4 5 1 2 3]);
    % multiply by weight variance
    if options.Normalised
        % this weight normalisation has unit norm
        weights = pagemtimes(obj.Eij_sqrt, weights); 
        % compensate for Fourier normalisation?
        weights = weights / sqrt(obj.n_DFT^3);
    else
        weights = pagemtimes(obj.Eij_four, weights);
        % compensate for Fourier normalisation
        weights = weights / obj.n_DFT^3;
    end
    % squeeze to 3 N N N
    weights = squeeze(weights);
    % enforce conjugate symmetry exactly since signal is real valued
    iconj   = [1 N:-1:2];
    weights = 1/2*(weights + conj(weights(:,iconj,iconj,iconj)));
    
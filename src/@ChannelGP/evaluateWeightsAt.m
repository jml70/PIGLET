function u_at_X = evaluateWeightsAt(obj, weights, X)
    % evaluateWeightsAt(obj, weights, X)
    %
    % evaluate the weights tensor at specified query points
    %
    % Input:
    %   weights     (obj.n_basis, 3, obj.n_k2, obj.n_k3, T) tensor of weights
    %   X           (3,P)   matrix of query coordinates
    % Output:
    %   u_at_X      (3,P,T) array of velocity at query coordinates for each repeat
    arguments
        obj     (1,1)       GPChannelFlowCorrelation
        weights (:,3,:,:,:) % n_spline,3,k2,n_k3,T array of weights
        X       (3,:)       % (3,P) matrix of query coordinates
    end
    P       = size(X,2);        %number of data
    T       = size(weights,5);  %number of repeats
    n_k2    = obj.n_k2;
    n_k3    = obj.n_k3;
    n_spline= obj.n_basis(1);
    assert(size(weights,1) == n_spline, 'size(weights,1) should match number of spline basis functions')
    assert(size(weights,3) == obj.n_k2, 'size(weights,3) should match length(obj.k2vec)')
    assert(size(weights,4) == obj.n_k3, 'size(weights,4) should match length(obj.k3vec)')

    %% check: would it be faster to use ordinary DFT?
    [~,d1]      = knnsearch(obj.x1vec(:), X(1,:)');
    [~,d2]      = knnsearch(obj.r2vec(:), X(2,:)');
    [~,d3]      = knnsearch(obj.r3vec(:), X(3,:)');
    b_use_grid  = max(d1) < eps(10*max(abs(obj.x1vec))) ...
                & max(d2) < eps(10*max(abs(obj.r2vec))) ...
                & max(d3) < eps(10*max(abs(obj.r3vec)));
    if b_use_grid
        u_at_X = obj.evaluateWeightsOnGrid(weights, X);
        return;
    end

    %% get spline basis functions
    Phi         = obj.splinebasis(X(1,:)); % P x n_spline

    %% avoid overhead for parfor
    k2vec       = obj.k2vec;
    k3vec       = obj.k3vec;
    nufft_tolerance=obj.nufft_tolerance;

    %% evaluate inner product with spline coefficients
    weights     = permute(weights, [3 4 2 5 1]);%n_k2,n_k3,3,T,n_spline
    u_at_X      = zeros(P,3,T);
    
    for b = 1 : n_spline
        %% identify which points require this spline coefficient to be computed
        isused  = find(Phi(:,b));
        if isempty(isused)
            continue;
        end

        %% compute spline coefficients
        FT = finuift2grid(k2vec, k3vec, ...
            reshape(weights(:,:,:,:,b), n_k2, n_k3, 3*T), ...
            -X(2:3,isused)', ...
            nufft_tolerance);

        %% evaluate inner product with spline basis and coefficients
        u_at_X(isused,:) = u_at_X(isused,:) + Phi(isused,b) .* FT;
    end

    u_at_X      = permute(u_at_X,[2 1 3]);% output is (3,P,T)
end

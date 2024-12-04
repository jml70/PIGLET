function u_at_X = evaluateFeatureAt(obj, feature, X)
    % evaluateFeatureAt(obj, feature, X)
    %
    % evaluate the feature tensor at specified query points
    %
    % Input:
    %   feature     (obj.n_basis, 3, obj.n_k2, obj.n_k3) tensor of features
    %   X           (3,:)   (3,P) matrix of query coordinates
    % Output:
    %   u_at_X      (3,:)   (3,P) matrix of velocity at query coordinates
    arguments
        obj     (1,1)       GPChannelFlowCorrelation
        feature (:,3,:,:)   % n_spline,3,k2,n_k3 matrix of features
        X       (3,:)       % (3,P) matrix of query coordinates
    end
    P       = size(X,2);%number of data
    n_spline= obj.n_basis(1);
    assert(size(feature,1) == n_spline, 'size(feature,1) should match number of spline basis functions')
    assert(size(feature,3) == obj.n_k2, 'size(feature,3) should match length(obj.k2vec)')
    assert(size(feature,4) == obj.n_k3, 'size(feature,4) should match length(obj.k3vec)')

    %% get spline basis functions
    Phi         = obj.splinebasis(X(1,:)); % P x n_spline

    %% avoid overhead for parfor
    k2vec       = obj.k2vec;
    k3vec       = obj.k3vec;
    nufft_tolerance=obj.nufft_tolerance;

    %% get spline coefficients
    
    spcoefs     = zeros(P, n_spline, 3);
    feature     = permute(feature, [3 4 1 2]);
    for b = 1 : n_spline
        %% identify which points require this spline coefficient to be computed
        isused  = find(Phi(:,b));
        if isempty(isused)
            continue;
        end
        %% compute spline coefficients
        for i = 1 : 3
            spcoefs(isused,b,i) = nuift2grid(k2vec, k3vec, feature(:,:,b,i), -X(2:3,isused)', nufft_tolerance);
        end
        %spcoefs(isused,b,:) = finuift2grid(k2vec, k3vec, squeeze(feature(:,:,b,:)), -X(2:3,isused)', nufft_tolerance);
    end
    %feature     = permute(feature, [3 4 1 2]);% n_k2 x n_k3 x n_spline x 3
    %spcoefs     = finuift2grid(obj.k2vec, obj.k3vec, feature(:,:,:), -X(2:3,:).', obj.nufft_tolerance);
    %spcoefs     = reshape(spcoefs, [P n_spline 3]);

    %% evaluate inner product with spline basis and coefficients
    u_at_X      = zeros(P,3);
    for c = 1 : 3
        u_at_X(:,c)=dot(Phi, spcoefs(:,:,c), 2);
    end
    u_at_X      = u_at_X';% output is (3,P)

    %% undo sort
    %u_at_X(:,order)=u_at_X;
end

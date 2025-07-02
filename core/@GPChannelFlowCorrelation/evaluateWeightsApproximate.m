function u_at_X = evaluateWeightsApproximate(obj, feature, X)
    % evaluateWeightsApproximate(obj, feature, X)
    %
    % evaluate the feature tensor at specified query points
    % approximated using spline interpolation from a regular grid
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

    error('do not use this')
    
    %% evaluate inverse transform onto on uniform grid 
    % (alpha,3,obj.r2vec,obj.r3vec)
    alpha_x2x3  = ifft(ifft(feature,[],4),[],3,'symmetric');
    alpha_x2x3  = fftshift(fftshift(alpha_x2x3,4),3);
    alpha_x2x3  = permute(alpha_x2x3,[3 4 1 2]);% r2,r3,x1,3

    %% find spline coefficients
    B_spline    = obj.splinebasis(X(1,:),0); % P x n_spline

    %% interpolate, assuming periodicity
    dx2         = diff(obj.r2vec(1:2));
    dx3         = diff(obj.r3vec(1:2));
    r2_pad      = [obj.r2vec(1)+[-2 -1]*dx2, obj.r2vec, obj.r2vec(end)+[1 2]*dx2];
    r3_pad      = [obj.r3vec(1)+[-2 -1]*dx3, obj.r3vec, obj.r3vec(end)+[1 2]*dx3];
    alpha_x2x3  = padarray(alpha_x2x3, [2 2 0 0], 'circular', 'both');

    L2          = obj.domain(2);
    L3          = obj.domain(3);
    X2_wrap     = mod(X(2,:)' + L2/2, L2) - L2/2;
    X3_wrap     = mod(X(3,:)' + L3/2, L3) - L3/2;
    alpha_X     = zeros(P,obj.n_basis,3);
    for ix = 1 : n_spline
        isused  = find(B_spline(:,ix));
        for c = 1 :3
            alpha_X(isused,ix,c) = interpn(r2_pad, r3_pad, alpha_x2x3(:,:,ix,c), X2_wrap(isused,1), X3_wrap(isused,1), 'spline');
        end
    end
    u_at_X      = sum(alpha_X .* full(B_spline), 2);
    u_at_X      = reshape(u_at_X, [P,3]);
    u_at_X      = u_at_X';


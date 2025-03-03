function H_dot_PhiW = featureVector(obj, X, W)
    % feat = featureVector(obj, X, W)
    %
    % compute the inner product of the velocity covariance tensor
    % to find a feature vector which can be evaluated with
    % evaluateFeatureAt(X*, W)
    arguments
        obj     (1,1)   GPChannelFlowCorrelation
        X       (3,:)   double
        W       (3,:,:) double
    end
    
    %% sanity checking
    P           = size(X,2);% size of data
    T           = size(W,3);% size of repeats
    assert(size(W,2) == P, 'expected X to be same size as W')
    n_spline    = obj.n_basis(1);%number of spline coefficients

    %% evaluate inner product with spline basis functions
    B0_m        = obj.splinebasis(X(1,:), 0);   % spline basis (P, n_spline)
    B0_transp   = B0_m';
    Phi_dot_W   = zeros(3*n_spline, P, T);
    for t = 1 : T
        Phi_dot_W(:,:,t) = ...
            full([B0_transp.*W(1,:,t); B0_transp.*W(2,:,t); B0_transp.*W(3,:,t)]);% 3*n_spline x P
    end
    
    %% evaluate nonuniform Fourier transform
    PhiW_ft = zeros(obj.n_k2, obj.n_k3, T, 3*n_spline);
    for i = 1 : 3*n_spline
        %% skip computation of zero elements
        % Phi_dot_W is sparse, which slows down the computation of the
        % nonuniform fourier transform, because many zero elements are
        % included which make no contribution to the sum. here, we skip
        % those 
        isnonzero= find(any(Phi_dot_W(i,:,:), 3));
        if isempty(isnonzero)
            continue;
        end
        %% do nufft
        % minus sign -X([2 3],:) because
        % nufft2grid computes exp(-i*k*x) and we want exp(+i*k*x)
        [PhiW_ft(:,:,:,i),k2,k3] = finufft2grid(...
            shiftdim(Phi_dot_W(i,isnonzero,:),1), ...
            -X([2 3],isnonzero).', ...
            [obj.n_k2 obj.n_k3], ....
            obj.domain([2 3]), ...
            obj.nufft_tolerance);
        % permute to 
        assert(isequal(k2, obj.k2vec), 'expected k2 to match')
        assert(isequal(k3, obj.k3vec), 'expected k3 to match')
    end

    %% evaluate inner product with Fourier coefficients
    % reshape from (n_spline,3,n_spline,3,n_k2,n_k3)
    % to           (3*n_spline,3*n_spline,n_k2,n_k3)
    H_k         = reshape(obj.Rij_four, [3*n_spline 3*n_spline obj.n_k2 obj.n_k3]);
    % reorder to (3*n_spline,T,n_k2,n_k3)
    PhiW_ft     = permute(PhiW_ft, [4 3 1 2]);
    H_dot_PhiW  = pagemtimes(H_k, PhiW_ft);
    clear H_k;
    % reshape to n_spline,3,n_k2,n_k3,T feature tensor
    H_dot_PhiW  = reshape(H_dot_PhiW, n_spline, 3, T, obj.n_k2, obj.n_k3);
    H_dot_PhiW  = permute(H_dot_PhiW, [1 2 4 5 3]);
end


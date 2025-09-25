function H_dot_PhiW = weightVector(obj, X, W, options)
    % feat = weightVector(obj, X, W)
    %
    % compute the inner product of the velocity covariance tensor
    % to find a weight vector which can be evaluated with
    % evaluateWeightsAt(X*, W)
    %
    % Input:
    %   X       (3,P)       coordinates of points
    %   W       (3,P,T)     whitened observation vector
    %   Normalised (1,1)    normalised output
    % Output:
    %   weights (obj.n_basis,3,obj.n_k2,obj.n_k3,T) weights for evaluateWeightsAt 
    arguments
        obj     (1,1)   GPChannelFlowCorrelation
        X       (3,:)   double
        W       (3,:,:) double
        options.Normalised (1,1) logical = false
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
        %fprintf('%d nonzero = %f%%\n', length(isnonzero), length(isnonzero)/P*100);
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
    % reorder to (3*n_spline,T,n_k2,n_k3)
    PhiW_ft     = permute(PhiW_ft, [4 3 1 2]);
    % multiply by the covariance if spline weights in Fourier space
    kernel      = pagemtimes(obj.kernelFactor, 'none', obj.kernelFactor, 'ctranspose');
    if options.Normalised
        % returns a normalised output
        H_dot_PhiW  = pagemtimes(obj.kernelFactor, PhiW_ft);
        % account for DFT normalisation in definition of obj.Rij_four_sqrt
        H_dot_PhiW  = H_dot_PhiW / (obj.n_k2*obj.n_k3);
    else
        % reshape from (n_spline,3,n_spline,3,n_k2,n_k3)
        % to           (3*n_spline,3*n_spline,n_k2,n_k3)
        H_k         = reshape(obj.Rij_four, [3*n_spline 3*n_spline obj.n_k2 obj.n_k3]);
        H_dot_PhiW  = pagemtimes(H_k, PhiW_ft);
        clear H_k;
    end
    % reshape to n_spline,3,n_k2,n_k3,T feature tensor
    H_dot_PhiW  = reshape(H_dot_PhiW, n_spline, 3, T, obj.n_k2, obj.n_k3);
    H_dot_PhiW  = permute(H_dot_PhiW, [1 2 4 5 3]);
    % ensure that the DC mode is real
    H_dot_PhiW(:,:,1,1,:) = real(H_dot_PhiW(:,:,1,1,:));
end


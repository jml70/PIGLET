function [R_dot_w, weights] = covarianceInnerProduct(obj, xP, xQ, wQ, options)
    % covarianceInnerProduct(xP, xQ, wQ)
    %
    % Evaluate the inner product of the covariance tensor 
    % R(xP,xQ) 
    % with the targets wQ at locations xQ
    % Input:
    %   xP  (:,P)   spatial(&temporal) coordinates at which to evaluate covariance
    %   xQ  (:,Q)   spatial(&temporal) coordinates at which to evaluate targets
    %   wQ  (3,Q,T) targets sampled at each of Q points
    % Output:
    %   RQ  (3,P,T) inner product between R(xP,xQ) and wQ
    %   weights (:,T)
    %           process weights for which R(xP,xQ)*wQ is evaluated using designMatrixProduct
    arguments
        obj     (1,1)   HomogeneousGP
        xP      (3,:)   double
        xQ      (3,:)   double
        wQ      (3,:,:)   double
        options.Approximate (1,1) logical = false % optional argument for consistency with superclass, ignored
    end

    %% check input dimensions
    D   = obj.inputDimension; % input dimension
    P   = size(xP,2);
    Q   = size(xQ,2);
    T   = size(wQ,3);
    assert(size(wQ, 2) == Q, 'wQ must be of size (3,%d,:)', Q);

    %% compute covariance inner product
    % u(x) = Phi(x) * w
    % R(xP,xQ) = Phi(xP) * Cov(w,w) * Phi(xQ)^*
    %
    % the basis functions Phi(x) are complex exponentials
    %   Phi(x) = exp(i k.x)

    kernel = obj.kernel(); % (3,3,n_x(1),n_x(2),n_x(3))
    % we use a simple for loop over the different realisations here
    % because the memory requirement for finufft3grid can become obscene
    R_dot_w= zeros(3,P,T);
    weights= zeros(3,T,obj.n_x(1),obj.n_x(2),obj.n_x(3));
    chunksz= maxNumCompThreads;
    tchunks= arrayfun(@(i) i:min(i+chunksz-1, T), 1:chunksz:T, 'UniformOutput', false);
    for c = 1 : length(tchunks)
        t = tchunks{c};
        % evaluate nonuniform FFT at xQ with targets wQ to get weights
        wQ_chunk = permute(wQ(:,:,t), [2 1 3]); % Q,3,Nt
        [dft,k1,k2,k3] = finufft3grid(wQ_chunk(:,:), xQ', ...
            obj.n_x, obj.domainSize, obj.nufft_tolerance);
        assert(isequal(k1, obj.k1vec) && isequal(k2, obj.k2vec) && isequal(k3, obj.k3vec), ...
            'wavenumbers returned by finufft3grid do not match obj.k1vec, k2vec, k3vec');
        dft = reshape(dft, obj.n_x(1), obj.n_x(2), obj.n_x(3), 3, length(t));
        dft = permute(dft, [4 5 1 2 3]); % 3,Nt,n_x(1),n_x(2),n_x(3)
    
        % multiply by kernel factor in Fourier space
        weights_t = pagemtimes(kernel, dft); % (3,3,n_x(1),n_x(2),n_x(3)) * (3,Nt,n_x(1),n_x(2),n_x(3)) -> (3,Nt,n_x(1),n_x(2),n_x(3))
        % enforce conjugate symmetry
        ik1p      = [1 obj.n_x(1):-1:2];
        ik2p      = [1 obj.n_x(2):-1:2];
        ik3p      = [1 obj.n_x(3):-1:2];
        weights_t = 0.5*(weights_t + conj(weights_t(:,:,ik1p,ik2p,ik3p)));

        % evaluate at xP using nonuniform FFT
        R_dot_w(:,:,t) = obj.designMatrixProduct(weights_t, xP); % (3,P)

        % store weights
        if nargout > 1
            weights(:,t,:,:,:) = weights_t; % (3,Nt,obj.n_x(1),obj.n_x(2),obj.n_x(3))
        end
    end
end
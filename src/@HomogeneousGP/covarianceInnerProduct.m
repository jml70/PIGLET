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
    %   weights (3,T,obj.n_x(1),obj.n_x(2),obj.n_x(3)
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

    % evaluate nonuniform FFT at xQ with targets wQ to get weights
    % reshape wQ to (Q, 3*T)
    wQ  = permute(wQ, [2 1 3]); % (Q,3,T)
    wQ  = reshape(wQ, Q, 3*T);
    [dft,k1,k2,k3] = finufft3grid(obj.k1vec, obj.k2vec, obj.k3vec, ...
                wQ', ...
                xQ', ...
                obj.nufft_tolerance); % Q x 3*T
    assert(isequal(k1, obj.k1vec) && isequal(k2, obj.k2vec) && isequal(k3, obj.k3vec), ...
        'wavenumbers returned by finufft3grid do not match obj.k1vec, k2vec, k3vec');
    dft = reshape(dft, obj.n_x(1), obj.n_x(2), obj.n_x(3), 3, T); % n_x(1),n_x(2),n_x(3),3,T
    dft = permute(dft, [4 5 1 2 3]); % 3,T,n_x(1),n_x(2),n_x(3)

    % multiply by kernel factor in Fourier space
    kernel = obj.kernel(); % (3,3,n_x(1),n_x(2),n_x(3))
    weights = pagemtimes(kernel, dft); % (3,3,n_x(1),n_x(2),n_x(3)) * (3,T,n_x(1),n_x(2),n_x(3)) -> (3,T,n_x(1),n_x(2),n_x(3))

    % evaluate at xP using nonuniform FFT
    R_dot_w = obj.designMatrixProduct(weights, xP); % (3,P,T)
end
function K = covarianceTensor(obj, xP, xQ, options)
    % covarianceTensor   
    % Evaluate velocity covariance tensor between two sets of points
    %
    % Input:
    %   xP          (3, P) coordinates of first set of points
    %   xQ          (3, Q) coordinates of second set of points
    %
    % Options:
    %   Matrix      (1,1) logical
    %               if true, return covariance matrix K (3*P, 3*Q)
    %               if false, return (3,P,3,Q) tensor
    %   Approximate (1,1) logical
    %               if true, use approximate method to compute covariance
    %               (not implemented, included for compatibility with BaseGP)
    % Output:
    %   K           (3,P,3,Q) tensor of covariance between points in xP and xQ
    % or, if options.Matrix is true,
    %   K           (3*P, 3*Q) covariance matrix between points in xP and xQ
    arguments
        obj         (1,1)       HomogeneousGP
        xP          (3,:)       double {mustBeReal,mustBeNonempty}
        xQ          (3,:)       double {mustBeReal,mustBeNonempty}
        options.Matrix  (1,1)   logical = false;
        options.Approximate (1,1) logical = false; % not implemented
    end

    %% check input sizes
    P           = size(xP,2);
    Q           = size(xQ,2);

    %% use NUFFT to compute covariance
    % the process is defined in Fourier space as
    % u(x) = sum_k w(k) exp(i k.x) = Phi(x) * w
    % where k are the wavenumbers on the grid, and w(k) are complex Gaussian
    % weights with covariance defined by the kernel factorisation
    % E(k,k') = < w(k) w(k')^* > = delta(k-k') * kernelFactor(k) * kernelFactor(k)'
    
    %chunksize = feature('numCores')*4; % process in chunks to save memory
    [k1m,k2m,k3m] = ndgrid(obj.k1vec, obj.k2vec, obj.k3vec); % obj.n_x(1), obj.n_x(2), obj.n_x(3)
    k1m       = shiftdim(k1m, -2); % 1,1,n1,n2,n3
    k2m       = shiftdim(k2m, -2);
    k3m       = shiftdim(k3m, -2);
    kernel    = obj.kernel(); % (3,3,M1,M2,M3)
    K = zeros(3,P,3,Q); % preallocate covariance tensor
    for q = 1 : Q
        % compute covariance between all points in xP and xQ(:,q)
        Phi_q    = exp(-1i * (k1m .* xQ(1,q) + k2m .* xQ(2,q) + k3m .* xQ(3,q))); % (1,1,M1,M2,M3)
        kernelPhi= kernel .* Phi_q; % (3,3,M1,M2,M3)
        K_q      = obj.designMatrixProduct(kernelPhi, xP); % (3,P,3)
        K(:,:,:,q) = K_q; % assign to tensor
    end

    %% format output
    if options.Matrix
        K = reshape(K, 3*P, 3*Q); % (3*P, 3*Q)
    end 
end
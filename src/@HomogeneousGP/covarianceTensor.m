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
    
    chunksize   = 1e8;%20*prod(obj.n_x); % process in chunks to accelerate calculation
    n_chunks    = ceil(P*Q / chunksize);
    n_Q_chunk   = ceil(Q / n_chunks);
    kernel      = obj.kernel(); % (3,3,n1,n2,n3)
    %K           = cell(1,1,1,n_Q_chunk); % preallocate covariance tensor
    K           = zeros(3,P,3,Q);
    for q = 1 : n_Q_chunk : Q
        % evaluate covariance using property that
        %   R(x,x') = Phi(x) * kernelFactor * kernelFactor' * Phi(x')'
        %           = Phi(x-x') * kernelFactor * kernelFactor' * Phi(0)'
        % and Phi(0) is the identity matrix
        
        % determine range of points qq to process in this chunk
        q_end   = min(q + n_Q_chunk - 1, Q);
        qq      = q : q_end;
        Q_chunk = length(qq);
        % compute all pairs of points between xP and xQ(:,qq)
        rPQ     = xP - reshape(xQ(:,qq), [3,1,Q_chunk]); % (3,P,Q_chunk)
        % compute covariance for this chunk
        K_chunk = obj.designMatrixProduct(kernel, rPQ(:,:)); % (3,P*Q_chunk,3)
        K_chunk = reshape(K_chunk, [3, P, Q_chunk, 3]);
        K_chunk = permute(K_chunk, [1 2 4 3]); % (3,P,3,Q_chunk)

        chunk   = ceil(q/n_Q_chunk);
        %K{1,1,1,chunk} = K_chunk; % assign to cell array
        K(:,:,:,qq)= K_chunk;
    end
    %K           = cell2mat(K); % (3,P,3,Q)
    
    %% format output
    if options.Matrix
        K = reshape(K, 3*P, 3*Q); % (3*P, 3*Q)
    end 
end
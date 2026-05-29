function vectorWeights = toVectorWeights(obj, tensorWeights, options)
    % convert weights in complex-valued format (for use with NUFFT)
    % to real-valued format (for use with designMatrixProduct)
    %
    % Input:
    %   tensorWeights  (3,T,n1,n2,n3) double
    %                   tensor weights for each Fourier mode
    % Output:
    %   vectorWeights  (3*n1*n2*n3,T) double
    %                   vector of weights for each Fourier mode
    arguments
        obj            (1,1)       HomogeneousGP
        tensorWeights  (3,:,:,:,:) double
        options.Normalised (1,1)   logical = false % whether to normalise the weights by the standard deviation of the process
    end

    %% check input sizes
    T = size(tensorWeights,2); % number of repeats
    assert(size(tensorWeights,3) == obj.n_x(1), 'size(tensorWeights,3) should match length(obj.x1vec)');
    assert(size(tensorWeights,4) == obj.n_x(2), 'size(tensorWeights,4) should match length(obj.x2vec)');
    assert(size(tensorWeights,5) == obj.n_x(3), 'size(tensorWeights,5) should match length(obj.x3vec)');

    %% normalise by standard deviation if requested
    if options.Normalised    
        % subtract mean
        tensorWeights     = tensorWeights - obj.meanWeights;
        % normalise by standard deviation
        % factor of prod(obj.n_x) appears due to dft normalisation
        ranktol           = 1e-6; % tolerance for rank deficiency in least squares solve, used when the kernel is not full rank
        tensorWeights     = pagelsqminnorm(obj.kernelFactor * sqrt(prod(obj.n_x)), tensorWeights, ranktol);
    end

    %% convert from complex tensor to real vector format
    switch(obj.weightFormat)
    case 1
        % method 1: fourier transform
        % enforce conjugate symmetry of real valued field in Fourier space
        % ik1p            = [1 obj.n_x(1):-1:2];
        % ik2p            = [1 obj.n_x(2):-1:2];
        % ik3p            = [1 obj.n_x(3):-1:2];
        % tensorWeights   = 0.5*(tensorWeights + conj(tensorWeights(:,:,ik1p,ik2p,ik3p)));
        % inverse transform, forcing real output
        tensorWeights   = ifft(ifft(ifft(tensorWeights,[],3),[],4),[],5);%,'symmetric');
        tensorWeights   = real(tensorWeights) * sqrt(prod(obj.n_x));
        % permute to (n1,n2,n3,3,T)
        tensorWeights   = permute(tensorWeights, [3 4 5 1 2]); % n1,n2,n3,3,T
        % flatten to (3*n1*n2*n3,T)
        vectorWeights   = reshape(tensorWeights, [], T);
    case 2
        % method 2: complex conjugate pairs
        % enforce conjugate symmetry of real valued field in Fourier space
        ik1p            = [1 obj.n_x(1):-1:2];
        ik2p            = [1 obj.n_x(2):-1:2];
        ik3p            = [1 obj.n_x(3):-1:2];
        tensorWeights   = 0.5*(tensorWeights + conj(tensorWeights(:,:,ik1p,ik2p,ik3p)));
        % convert from complex valued format to real valued format 
        vectorWeights   = real(tensorWeights) + imag(tensorWeights);
        % permute to (n1,n2,n3,3,T)
        vectorWeights   = permute(vectorWeights, [3 4 5 1 2]); % n1,n2,n3,3,T
        % flatten to (3*n1*n2*n3,T)
        vectorWeights   = reshape(vectorWeights, [], T);
    otherwise
        error('unknown method');
    end
end
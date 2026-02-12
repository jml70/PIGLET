function vectorWeights = toVectorWeights(obj, tensorWeights)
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
        obj             (1,1)       HomogeneousGP
        tensorWeights  (3,:,:,:,:) double
    end

    %% check input sizes
    T = size(tensorWeights,2); % number of repeats
    assert(size(tensorWeights,3) == obj.n_x(1), 'size(tensorWeights,3) should match length(obj.x1vec)');
    assert(size(tensorWeights,4) == obj.n_x(2), 'size(tensorWeights,4) should match length(obj.x2vec)');
    assert(size(tensorWeights,5) == obj.n_x(3), 'size(tensorWeights,5) should match length(obj.x3vec)');

    %% convert from complex tensor to real vector format
    % permute to (n1,n2,n3,3,T)
    tensorWeights   = permute(tensorWeights, [3 4 5 1 2]); % n1,n2,n3,3,T
    % convert from complex valued format to real valued format 
    vectorWeights = real(tensorWeights) + imag(tensorWeights);
    % flatten to (3*n1*n2*n3,T)
    vectorWeights = reshape(vectorWeights, [], T);
end
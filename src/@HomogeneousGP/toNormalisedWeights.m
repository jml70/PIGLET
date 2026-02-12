function normweights = toNormalisedWeights(obj, weights)
    % normalise weights to be real-valued with zero mean and  unit variance
    % 
    % Input:
    %  weights     (3, T, n_x(1), n_x(2), n_x(3)) double
    %              Fourier coefficients for each mode
    % Output:
    %  normweights (3*prod(n_x),T)
    %               normalised weights for each mode, reshaped to be a vector for each repeat
    arguments
        obj         (1,1)       HomogeneousGP
        weights     (3,:,:,:,:)   double
    end
    
    
    %% check input sizes
    T = size(weights,2); % number of repeats
    assert(size(weights,3) == obj.n_x(1), 'size(weights,3) should match length(obj.x1vec)');
    assert(size(weights,4) == obj.n_x(2), 'size(weights,4) should match length(obj.x2vec)');
    assert(size(weights,5) == obj.n_x(3), 'size(weights,5) should match length(obj.x3vec)');


    %% subtract mean
    weights     = weights - obj.meanWeights;
    
    %% normalise by standard deviation
    % factor of prod(obj.n_x) appears due to dft normalisation
    weights     = pagelsqminnorm(obj.kernelFactor * sqrt(prod(obj.n_x)), weights);

    %% convert from complex tensor to real vector format
    normweights = obj.toVectorWeights(weights);
end
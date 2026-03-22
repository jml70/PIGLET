function weights = toProcessWeights(obj, normweights)
    % unnormalise weights from real-valued format (for use with dataObjective)
    % to complex-valued format (for use with designMatrixProduct)
    %
    % Input:
    %   normweights    (3*prod(n_x),T) double
    %                   normalised weights for each mode, reshaped to be a vector for each repeat
    % Output:
    %   weights        (3,T,n_x(1),n_x(2),n_x(3)) double
    %                   Fourier coefficients for each mode
    arguments
        obj             (1,1)       HomogeneousGP
        normweights     (:,:)       double
    end

    %% check input sizes
    T = size(normweights,2); % number of repeats
    assert(size(normweights,1) == 3*prod(obj.n_x), ...
        'size(normweights,1) should match 3*prod(obj.n_x)');

    %% convert to tensor-valued weights
    weights     = obj.toTensorWeights(normweights); % 3,T,n1,n2,n3
    
    %% unnormalise by standard deviation
    % factor of prod(obj.n_x) appears due to dft normalisation
    % force cast to complex, since pagemtimes is 10x slower when mixing
    % real-complex inputs
    obj.kernelFactor = complex(obj.kernelFactor);
    weights     = pagemtimes(obj.kernelFactor, 'none', weights, 'none');
    weights     = weights * sqrt(prod(obj.n_x));

    %% add mean back in
    weights     = weights + obj.meanWeights;
end
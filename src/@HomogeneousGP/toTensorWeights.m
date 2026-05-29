function tensorWeights = toTensorWeights(obj, vectorWeights, options)
    % convert weights in vector-valued format (for use with designMatrixProduct)
    % to tensor-valued format (for use with NUFFT)
    %
    % Input:
    %   vectorWeights     (3*n1*n2*n3,T) double
    %                   vector-valued weights for each Fourier mode
    % Output:
    %   tensorWeights  (3,T,n1,n2,n3) double
    %                   tensor valued weights for each Fourier mode
    arguments
        obj             (1,1)   HomogeneousGP
        vectorWeights   (:,:)   double
        options.Normalised (1,1) logical = false % whether weights have been normalised by the standard deviation of the process
    end
    %% check input sizes
    T = size(vectorWeights,2); % number of repeats
    % determine odd-sized wavenumber grid
    k_nyq           = ceil((obj.n_x+1)/2);
    n_kappa         = obj.n_x;% + mod(obj.n_x+1,2); % add another wavenumber slice to make n_kappa odd
    
    if options.Normalised
        weightsize      = numel(obj.kernelFactor(1,:));
        assert(size(vectorWeights,1) == weightsize, ...
            'size(vectorWeights,1) should match numel(obj.kernelFactor(1,:)) for normalised weight format');
    else
        weightsize      = 3*prod(obj.n_x);
        assert(size(vectorWeights,1) == weightsize, ...
            'size(vectorWeights,1) should match 3*prod(obj.n_x)');
    end
    
    %% convert to tensor-valued weights
    % reshape to (3,n_kappa(1),n_kappa(2),n_kappa(3),T)
    tensorWeights   = reshape(vectorWeights, n_kappa(1), n_kappa(2), n_kappa(3), [], T); % n_kappa(1),n_kappa(2),n_kappa(3),3,T
    % permute to (3,T,n1,n2,n3)
    tensorWeights   = permute(tensorWeights, [4 5 1 2 3]); % 3,T,n1,n2,n3

    switch(obj.weightFormat)
    case 1
        % method 1: fourier transform
        % convert from real valued format to complex valued format for use with designMatrixProduct
        %tensorWeights   = fft(fft(fft(tensorWeights,[],3),[],4),[],5) / sqrt(prod(obj.n_x));
        tensorWeights   = tensorWeights  / sqrt(prod(obj.n_x));
        tensorWeights   = fft(tensorWeights,[],3);
        tensorWeights   = fft(tensorWeights,[],4);
        tensorWeights   = fft(tensorWeights,[],5);
    case 2
        % method 2: complex conjugate pairs
        ik1p = [1 obj.n_x(1):-1:2];
        ik2p = [1 obj.n_x(2):-1:2];
        ik3p = [1 obj.n_x(3):-1:2];
        tensorWeights = (1+1i)*tensorWeights;
        tensorWeights = 0.5*(tensorWeights + conj(tensorWeights(:,:,ik1p,ik2p,ik3p)));
    end

    %% account for normalisation if requested
    if options.Normalised    
        % factor of prod(obj.n_x) appears due to dft normalisation
        % force cast to complex, since pagemtimes is 10x slower when mixing
        % real-complex inputs
        obj.kernelFactor  = complex(obj.kernelFactor);
        tensorWeights     = pagemtimes(obj.kernelFactor, 'none', tensorWeights, 'none');
        tensorWeights     = tensorWeights * sqrt(prod(obj.n_x));
        % add mean back in
        tensorWeights     = tensorWeights + obj.meanWeights;
    end
end
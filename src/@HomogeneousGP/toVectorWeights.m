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

    %% permute to (n1,n2,n3,3,T)
    tensorWeights   = permute(tensorWeights, [3 4 5 1 2]); % n1,n2,n3,3,T
    %{
    %% if even, pad out to odd size
    k_nyq           = ceil((obj.n_x+1)/2);
    n_kappa         = k_nyq*2 - 1; % make n_kappa odd
    if mod(obj.n_x(1), 2) == 0
        % n1 is even, add wavenumber slice at Nyquist frequency
        % with complex conjugate symmetry
        % note that the wavenumber axis k1 is ordered e.g.
        %   obj.k1vec = [0 1 2 ... 7 -8 -7 ... -1] for n1=16
        % so we need to insert the Nyquist frequency slice at index k_nyq(1)+1
        % equivalent to wavenumber range
        %       k1odd = [0 1 2 ... 7 8 -8 -7 ... -1]
        ik_old      = [1 : k_nyq(1), k_nyq(1), (k_nyq(1)+1) : obj.n_x(1)];
        tensorWeights = tensorWeights(ik_old, :, :, :, :); % n_kappa(1), n2, n3, 3, T
        iconj2      = [1 obj.n_x(2):-1:2];
        iconj3      = [1 obj.n_x(3):-1:2];
        tensorWeights(k_nyq(1),:,:,:,:) = conj(tensorWeights(k_nyq(1)+1,iconj2,iconj3,:,:)); % add complex conjugate symmetry
    end
    if mod(obj.n_x(2), 2) == 0
        % n2 is even, add wavenumber slice at Nyquist frequency
        ik_old      = [1 : k_nyq(2), k_nyq(2), (k_nyq(2)+1) : obj.n_x(2)];
        tensorWeights = tensorWeights(:, ik_old, :, :, :); % n_kappa(1), n_kappa(2), n3, 3, T
        iconj1      = [1 n_kappa(1):-1:2];
        iconj3      = [1 obj.n_x(3):-1:2];
        tensorWeights(:,k_nyq(2),:,:,:) = conj(tensorWeights(iconj1,k_nyq(2)+1,iconj3,:,:)); % add complex conjugate symmetry
    end
    if mod(obj.n_x(3), 2) == 0
        % n3 is even, add wavenumber slice at Nyquist frequency
        ik_old      = [1 : k_nyq(3), k_nyq(3), (k_nyq(3)+1) : obj.n_x(3)];
        tensorWeights = tensorWeights(:, :, ik_old, :, :); % n_kappa(1), n_kappa(2), n_kappa(3), 3, T
        iconj1      = [1 n_kappa(1):-1:2];
        iconj2      = [1 n_kappa(2):-1:2];
        tensorWeights(:,:,k_nyq(3),:,:) = conj(tensorWeights(iconj1,iconj2,k_nyq(3)+1,:,:)); % add complex conjugate symmetry
    end

    %% convert to real-valued weights with complex conjugate symmetry
    % the real-valued weights are obtained by adding the real and imaginary parts
    vectorWeights = real(tensorWeights) + imag(tensorWeights);
    vectorWeights = reshape(vectorWeights, [], T);
    %}
    vectorWeights = reshape(tensorWeights, [], T);
end
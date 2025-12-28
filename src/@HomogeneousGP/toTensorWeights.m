function tensorWeights = toTensorWeights(obj, vectorWeights)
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
        vectorWeights     (:,:)   double
    end
    %% check input sizes
    T = size(vectorWeights,2); % number of repeats
    % determine odd-sized wavenumber grid
    k_nyq           = ceil((obj.n_x+1)/2);
    n_kappa         = obj.n_x;% + mod(obj.n_x+1,2); % add another wavenumber slice to make n_kappa odd
    assert(size(vectorWeights,1) == prod(n_kappa)*3, ...
        'size(vectorWeights,1) should match 3*prod(obj.n_x+mod(obj.n_x+1,2))');

    %% convert to tensor-valued weights
    % reshape to odd-sized wavenumber grid with wavenumber pairs
    
    tensorWeights   = reshape(vectorWeights, [n_kappa 3, T]); % n_kappa(1),n_kappa(2),n_kappa(3),3,T
    %{
    % fill in complex weights
    ipair1          = [1 n_kappa(1):-1:2];
    ipair2          = [1 n_kappa(2):-1:2];
    ipair3          = [1 n_kappa(3):-1:2];
    tensorWeights   = 1/2 * (tensorWeights + tensorWeights(ipair1,ipair2,ipair3,:,:)) ...
                    +1i/2 * (tensorWeights - tensorWeights(ipair1,ipair2,ipair3,:,:)); % n_kappa(1),n_kappa(2),n_kappa(3),3,T
    % if even, remove Nyquist frequency slice
    if mod(obj.n_x(1), 2) == 0
        % n1 is even, remove wavenumber slice at Nyquist frequency
        ik_old      = [1 : k_nyq(1)-1, (k_nyq(1)+1) : n_kappa(1)];
        tensorWeights = tensorWeights(ik_old, :, :, :, :); % obj.n_x(1), n_kappa(2), n_kappa(3), 3, T
    end
    if mod(obj.n_x(2), 2) == 0
        % n2 is even, remove wavenumber slice at Nyquist frequency
        ik_old      = [1 : k_nyq(2)-1, (k_nyq(2)+1) : n_kappa(2)];
        tensorWeights = tensorWeights(:, ik_old, :, :, :); % obj.n_x(1), obj.n_x(2), n_kappa(3), 3, T
    end
    if mod(obj.n_x(3), 2) == 0
        % n3 is even, remove wavenumber slice at Nyquist frequency
        ik_old      = [1 : k_nyq(3)-1, (k_nyq(3)+1) : n_kappa(3)];
        tensorWeights = tensorWeights(:, :, ik_old, :, :); % obj.n_x(1), obj.n_x(2), obj.n_x(3), 3, T
    end
    %}
    % permute to (3,T,n1,n2,n3)
    tensorWeights   = permute(tensorWeights, [4 5 1 2 3]); % 3,T,n1,n2,n3
end
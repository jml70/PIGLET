function [resnorm, grad] = dftresidual(X, Y, C, rho)
    % [resnorm, grad] = idftresidual(X, Y, C)
    %
    % evalate the sum of squares residual based on the Frobenius norm of
    %          N
    %   res = sum ||F_i||^2 * rho_i^2
    %         i=1
    % where the matrices F_i are defined by
    %   F   = ifft(G, N, 3)
    % with
    %   G_i = C_i * J_i * C_i' - Y_i
    %
    %   J_i = L_i*L_i' is a positive definite matrix parametrised by X_i
    %   Y_i is the objective in Fourier space
    %   C_i is a weighting matrix

    arguments
        X           (:,1)   
        Y           (:,:,:) 
        C           (:,:,:) 
        rho         (:,1)   
    end
    N       = size(rho,1);  % number of total Fourier modes
    assert(mod(N,2)==1, 'expected number of Fourier modes to be odd');
    n_basis = size(C, 1);   % number of observables
    n_modes = size(C, 2);   % number of independent modes 
    assert(size(Y,3) == N, 'expected size(Y,3) to match number of Fourier modes');
    assert(size(C,3) == N, 'expected size(C,3) to match number of Fourier modes');
    assert(size(Y,1) == n_basis && size(Y,2) == n_basis, 'expected size(Y,[1 2]) to match size(C, 1)');
    assert(length(X)==n_modes^2*N, 'expected numel(X)=n_modes^2*N')
    X       = reshape(X, [n_modes n_modes N]);
    
    %% evaluate residual
    G       = zeros(n_basis, n_basis, N);
    for i = 1 : N
        % evaluate mode
        X_i     = X(:,:,i);
        L       = tril(X_i,0) + 1i*triu(X_i, 1).';
        CL      = C(:,:,i) * L;
        G(:,:,i)= CL*CL' - Y(:,:,i);
    end
    % inverse transform padded to only use Fourier modes with k>0
    F       = ifft(G, N, 3);
    % evaluate weighted sum
    resnorm = pagenorm(F,'fro').^2;
    resnorm = sum(resnorm(:) .* rho(:).^2);

    %% evaluate gradient of residual with respect to X
    if nargout < 2
        return;
    end

    %% evaluate gradient
    grad        = zeros(n_modes, n_modes, N);
    Z           = fft(F .* reshape(rho.^2, [1 1 N]), N, 3) / (2*N);
    for p = 1 : N
        % apply observation matrix to Z
        CZC     = C(:,:,p)' * Z(:,:,p) * C(:,:,p);
        % evaluate gradient
        %   Z_ij dJ_ij / dX_pq
        L       = tril(X(:,:,p),0) + 1i*triu(X(:,:,p), 1).';
        dRdXp   = 4*(CZC+CZC')*L;
        dRdXp   = tril(real(dRdXp), 0) + tril(imag(dRdXp), -1).';
        grad(:,:,p)=dRdXp;
    end

    %% reshape gradient
    % flatten
    grad        = grad(:);
end
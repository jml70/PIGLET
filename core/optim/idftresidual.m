function [resnorm, grad, Lambda_pos, Lambda_neg] = idftresidual(X, Y, C, rho, Lambda_pos, Lambda_neg)
    % [resnorm, grad] = idftresidual(X, Y, C)
    %
    % evalate the sum of squares residual based on the Frobenius norm of
    %          N
    %   res = sum ||F_i||^2 * rho_i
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
        Lambda_pos  (:,:)   = []
        Lambda_neg  (:,:)   = []
    end
    N       = size(rho,1);  % number of total Fourier modes
    assert(mod(N,2)==1, 'expected number of Fourier modes to be odd');
    M       = (N+1)/2;      % number of independent Fourier modes
    n_basis = size(C, 1);   % number of observables
    n_modes = size(C, 2);   % number of independent modes 
    assert(size(Y,3) == M, 'expected size(Y,3) to match number of independent Fourier modes');
    assert(size(C,3) == M, 'expected size(C,3) to match number of independent Fourier modes');
    assert(size(Y,1) == n_basis && size(Y,2) == n_basis, 'expected size(Y,[1 2]) to match size(C, 1)');
    assert(length(X)==n_modes^2*M, 'expected numel(X)=n_modes^2*N')
    X       = reshape(X, [n_modes n_modes M]);

    %% ensure that DC fourier mode will be real valued
    assert(isreal(C(:,:,1)), 'expected C(:,:,1) to be real');
    assert(isreal(Y(:,:,1)), 'expected Y(:,:,1) to be real');
    X(:,:,1)= tril(X(:,:,1));
    Y(:,:,1)= real(Y(:,:,1));
    C(:,:,1)= real(C(:,:,1));
    
    %% evaluate residual
    G       = zeros(n_basis, n_basis, M);
    for i = 1 : M
        % evaluate mode
        X_i     = X(:,:,i);
        L       = tril(X_i,0) + 1i*triu(X_i, 1).';
        CL      = C(:,:,i) * L;
        G(:,:,i)= CL*CL' - Y(:,:,i);
    end
    % inverse transform padded to only use Fourier modes with k>0
    F       = ifft(G, N, 3, 'symmetric');
    % evaluate weighted sum
    resnorm = pagenorm(F,'fro').^2;
    resnorm = sum(resnorm(:) .* rho);
    clear F;

    %% evaluate gradient of residual with respect to X
    if nargout < 2
        return;
    end

    %% evaluate weighting function for Fourier modes
    if isempty(Lambda_pos) || isempty(Lambda_neg)
        Lambda_pos  = zeros(M);
        Lambda_neg  = zeros(M);
        w           = exp(1i*2*pi/N);
        n           = (0 : (N-1))';
        wn          = w.^n;
        for p = 0 : M-1
            for q = 0 : M-1
                Lambda_neg(p+1,q+1) = sum(wn.^p .* wn.^q .* rho) / N^2;
                Lambda_pos(p+1,q+1) = sum(wn.^(-p) .* wn.^q .* rho) / N^2;
            end
        end
        Lambda_neg  = real(Lambda_neg);
        Lambda_pos  = real(Lambda_pos);
        % compensate for double sum for fourier mode at k=0
        Lambda_pos(:,1) = Lambda_pos(:,1)/2;
        Lambda_pos(1,:) = Lambda_pos(1,:)/2;
        Lambda_neg(:,1) = Lambda_neg(:,1)/2;
        Lambda_neg(1,:) = Lambda_neg(1,:)/2;
    end

    %% evaluate gradient
    grad        = zeros(n_modes, n_modes, M);
    
    for p = 1 : M
        % find weighted residual
        Zpos    = sum(G.*shiftdim(Lambda_pos(:,p), -2), 3);
        Zneg    = conj(sum(G.*shiftdim(Lambda_neg(:,p), -2), 3));
        % apply observation matrix
        Zpos    = C(:,:,p)' * Zpos * C(:,:,p);
        Zneg    = C(:,:,p)' * Zneg * C(:,:,p);
        Z       = Zpos + Zneg;
        % evaluate gradient
        %   Z_ij dJ_ij / dX_pq
        L       = tril(X(:,:,p),0) + 1i*triu(X(:,:,p), 1).';
        dRdXp   = 4*(Z+Z')*L;
        dRdXp   = tril(real(dRdXp), 0) + tril(imag(dRdXp), -1).';
        grad(:,:,p)=dRdXp;
    end

    %% reshape gradient
    % zero out contribution from complex values in X(:,:,1)
    grad(:,:,1) = tril(grad(:,:,1));
    % flatten
    grad        = grad(:);
end
function [resnorm, grad, rhoinfo] = idft2residual(X, Y, C, rho)
    % [resnorm, grad] = idft2residual(X, Y, C, rho)
    %
    % evalate the sum of squares residual based on the Frobenius norm of
    %          P   Q
    %   res = sum sum ||F(:,:,i,j)||^2 * rho(i,j)^2
    %         i=1 j=1
    % where the matrices F_i are defined by
    %   F   = ifft(ifft(G, P, 3), Q, 4)
    % with
    %   G(:,:,i,j) = C{i,j} * J_ij * C_{i,j}' - Y_{i,j}
    %
    %   J_i = L_i*L_i' is a positive definite matrix parametrised by X_i
    %   Y_i is the objective in Fourier space
    %   C_i is a weighting matrix
    arguments
        X           (:,1)   
        Y           (:,:)   cell
        C           (:,:)   cell
        rho         (:,:)
    end
    P       = size(Y, 1);     % number of Fourier modes in k2 direction
    Q       = size(Y, 2);     % number of Fourier modes in k3 direction
    assert(mod(P,2)==1, 'expected number of Fourier modes to be odd');
    assert(mod(Q,2)==1, 'expected number of Fourier modes to be odd');
    M       = (P*Q+1)/2;    % number of independent Fourier modes
    assert(size(C,1) == P, 'expected cell array C to be same size as Y');
    assert(size(C,2) == Q, 'expected cell array C to be same size as Y');

    n_basis     = size(C{1,1}, 1);   % number of observables
    n_modes     = size(C{1,1}, 2);   % number of independent modes 
    for m = 1 : P*Q
        assert(size(Y{m},1) == n_basis && size(Y{m},2) == n_basis, 'expected size(Y{%d}) to be consistent with C');
    end
    assert(length(X)==n_modes^2*M, 'expected numel(X)=n_modes^2*((P*Q+1)/2)')
    X       = reshape(X, [n_modes n_modes M]);

    % flag to use GPU acceleration
    usegpu  = false; gpuDeviceCount() > 0;

    %% argument validation for weighting matrix rho
    % this is optionally supplied as a structure with precomputed results
    % for speed
    if isstruct(rho)
        % extract precomputed weights 
        rhoinfo = rho;
        rho     = rhoinfo.rho;          % weighting function
        Lambda  = rhoinfo.Lambda;       % convolution matrix
        conjpairs=rhoinfo.conjpairs;    % conjugate pairs
        W_pos   = rhoinfo.W_pos;        % positive Fourier weights
        W_neg   = rhoinfo.W_neg;        % negative Fourier weights
    else
        % no pre-computed weights provided
        assert(isreal(rho), 'expected weighting function rho to be real');
        [Lambda, conjpairs] = idftmtx2(rho);
        W_pos   = Lambda.' * conj(Lambda);
        W_neg   = Lambda.' * Lambda;
        rhoinfo = struct('rho', rho, 'Lambda', Lambda, 'conjpairs', conjpairs, 'W_pos', W_pos, 'W_neg', W_neg);
    end
    assert(size(rho,1) == P, 'expected size(rho,1) to match size(Y,1)')
    assert(size(rho,2) == Q, 'expected size(rho,2) to match size(Y,2)')
    
    %% ensure that DC fourier mode will be real valued
    assert(isreal(C{1,1}), 'expected C{1,1} to be real');
    assert(isreal(Y{1,1}), 'expected Y{1,1} to be real');
    X(:,:,1)= real(X(:,:,1));
    Y{1,1}  = real(Y{1,1});
    C{1,1}  = real(C{1,1});

    %% evaluate residual
    G               = zeros(n_basis, n_basis, P, Q);
    for m = 1 : M
        % evaluate contribution mode
        ij          = conjpairs(m,1); % linear index of wavenumber
        ji          = conjpairs(m,2); % linear index of conjugate pair
        L           = tril(X(:,:,m),0) + 1i*triu(X(:,:,m), 1).';
        CL          = C{ij} * L;
        G_ij        = CL*CL' - Y{ij};
        G(:,:,ij)   = G_ij;
        G(:,:,ji)   = conj(G_ij);
    end
    % inverse transform padded to only use Fourier modes with k>0
    F       = ifft(ifft(G, [], 4), [], 3, 'symmetric');
    % evaluate trace to monitor residual
    F0      = F(:,:,1,1);
    fprintf('Tr(F0) = %g, ||diag(F0)||_inf = %g\n', trace(F0), max(abs(diag(F0))));
    % evaluate weighted sum
    resnorm = pagenorm(F,'fro').^2;
    resnorm = sum(resnorm(:) .* rho(:).^2);
    clear F;

    %% evaluate gradient of residual with respect to X
    if nargout < 2
        return;
    end
    
    %% evaluate gradient
    grad        = zeros(n_modes, n_modes, M);
    % truncate down G to just the conjugate pairs
    G           = G(:,:, conjpairs(:,1));
    if usegpu
        G       = gpuArray(G);
        W_pos   = gpuArray(W_pos);
        W_neg   = gpuArray(W_neg);
    end

    for p = 1 : M
        % find weighted residual
        Zpos    =      sum(G .* shiftdim(W_pos(:,p), -2), 3);
        Zneg    = conj(sum(G .* shiftdim(W_neg(:,p), -2), 3));
        Zpos    = gather(Zpos);
        Zneg    = gather(Zneg);
        Z       = Zpos + Zneg;
        % apply observation matrix
        ij      = conjpairs(p,1); % linear index of wavenumber
        Z       = C{ij}' * Z * C{ij};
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
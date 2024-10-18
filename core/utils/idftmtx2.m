function [C, pq_pairs] = idftmtx2(rho)
    % [C, j] = idftmtx2(rho)
    % 
    % for the (2M+1,2N+1) matrix of weights rho, return the convolution matrix C
    % and indices of non-trivial Fourier coefficients j such that
    %
    %   F   = reshape(2*real(C*G(j)), 2*M+1, 2*N+1)
    %       = ifft(ifft(G, [], 2), [], 1), 'symmetric') .* rho
    %
    % where it is assumed that F is a real valued signal
    arguments
        rho         (:,:)
    end
    P       = size(rho,1);
    Q       = size(rho,2);
    assert(mod(P,2) == 1, 'expected size(rho,1) to be odd')
    assert(mod(Q,2) == 1, 'expected size(rho,2) to be odd')
    M       = (P+1)/2;
    N       = (Q+1)/2;

    %% evaluate inverse discrete Fourier transform matrix
    % inverse transform defined for each dimension
    C1          = conj(dftmtx(P))/Q;
    C2          = conj(dftmtx(Q))/P;
    % the kronecker product below evaluates DFT over x1 direction and x2
    % direction for flattened vector G(:)
    C1          = kron(eye(Q), C1);
    C2          = kron(C2, eye(P));
    % order does not matter in performing inverse transform
    C           = C2*C1; % = C1*C2
    % weight by rho
    C           = rho(:) .* C;

    if nargout < 2
        return;
    end

    %% evaluate the real valued modes only
    % identify the complex conjugate pairings
    p_prime     = [1 P:-1:2];   % complex conjugate pair of p=1:P
    q_prime     = [1 Q:-1:2];   % complex conjugate pair of q=1:Q
    [pp_prime,qq_prime]= ndgrid(p_prime, q_prime);
    [pp,qq]     = ndgrid(1:P, 1:Q);
    pq_prime    = sub2ind([P, Q], pp_prime, qq_prime);
    pq          = sub2ind([P, Q], pp, qq);
    pq_pairs    = sort([pq(:) pq_prime(:)], 2, 'ascend');
    pq_pairs    = unique(pq_pairs,'rows','stable');
    n_indep     = (P*Q-1)/2 + 1;
    assert(size(pq_pairs, 1) == n_indep, 'expected %d independent pairs');
    assert(isequal(pq_pairs(1,:), [1 1]), 'expected first pair to be (1,1)');
    j           = pq_pairs(:,1);
    C           = C(:, j);     % retain only coefficients for these modes
    C(:,1)      = C(:,1)/2;    % correct for magnitude of repeated DC mode



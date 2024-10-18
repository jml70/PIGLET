function [resnorm, grad] = rdft2residual(X, Y, C, rho)
    % [resnorm, grad] = rdft2residual(X, Y, C, rho)
    %
    % evalate the sum of squares residual based on the Frobenius norm of
    %          P   Q
    %   res = sum sum ||F(:,:,i,j)||^2 * rho(i,j)
    %         i=1 j=1
    %
    % where the real-valued matrices F_i are defined by
    %   F   = ifft(ifft(G, P, 3), Q, 4)
    % with
    %   G(:,:,i,j) = C{i,j} * J_ij * C_{i,j}' - Y_{i,j}
    %
    %   J_i = L_i*L_i' is a positive definite matrix parametrised by X_i
    %   Y_i is the objective in Fourier space
    %   C_i is a weighting matrix
    arguments
        X           (:,1)   
        Y           (:,:,:,:)
        C           (:,:,:,:)
        rho         (:,:,:,:)
    end
    
    % validate size of inputs
    n_basis = size(rho, 1);     % number of observables
    P       = size(rho, 3);     % number of Fourier modes in k2 direction
    Q       = size(rho, 4);     % number of Fourier modes in k3 direction
    assert(size(rho,2)==n_basis, 'weight matrix rho must be a N x N x P x Q array, same size as Y');
    assert(mod(P,2)==1, 'expected number of Fourier modes to be odd');
    assert(mod(Q,2)==1, 'expected number of Fourier modes to be odd');
    Qhalf   = (Q+1)/2;          % size of truncated modes in k3 direction
    assert(size(C,3) == P, 'expected size(C,3) to be same as size(rho,1)');
    assert(size(C,4) == Q || size(C,4) == Qhalf, 'expected size(C,4) to be size(rho,2) or (1+size(rho,2))/2');
    assert(size(Y,3) == P, 'expected size(Y,3) to be same as size(rho,1)');
    assert(size(Y,4) == Q || size(Y,4) == Qhalf, 'expected size(Y,4) to be size(rho,2) or (1+size(rho,2))/2');
    
    n_basis     = size(C, 1);   % number of observables
    n_modes     = size(C, 2);   % number of independent modes 
    n_indep     = (P*Q+1)/2;    % number of independent Fourier modes
    assert(size(Y,1) == n_basis && size(Y,2) == n_basis, 'expected size(Y,[1 2]) to be consistent with C');
    assert(length(X)==n_modes^2*n_indep, 'expected numel(X)=n_modes^2*(P*Q+1)/2')

    %% evaluate mode pairs to map reduced X to full size X
    X           = reshape(X, [n_modes n_modes n_indep]);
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

    %% create half set of modes
    Xhalf       = zeros([n_modes n_modes P Qhalf]);
    Xhalf(:,:,pq_pairs(:,1)) = X;
    % duplicated modes correspond to complex conjugate, corresponding to
    % flipping sign of upper triangular half of X
    flipuppertri= tril(ones(n_modes),0) - triu(ones(n_modes),1);
    firsthalf   = pq_pairs(:,2) <= P*Qhalf;
    Xhalf(:,:,pq_pairs(firsthalf,2)) = X(:,:,pq_pairs(firsthalf,1)) .* flipuppertri;

    %% evaluate gradient and residual using full size X
    if nargout < 2
        resnorm = dft2residual(Xhalf(:), Y, C, rho, 'symmetric');
        return;
    end

    [resnorm, grad_half] = dft2residual(Xhalf(:), Y, C, rho, 'symmetric');
    % reshape output of symmetric transform
    grad_half = reshape(grad_half, [n_modes n_modes P (Q+1)/2]);

    %% evaluate gradient with respect to reduced X
    % evaluate chain rule
    grad        = 2*grad_half(:,:,pq_pairs(:,1));
    % eliminate duplicated mode 1 contribution
    grad(:,:,1) = tril(grad(:,:,1))/2;
    % flatten
    grad        = grad(:);
end

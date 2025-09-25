function G = transfer(H, H0, k)
    % G = transfer(H, H0)
    %
    % for positive definite Hermitian matrices H and H0, find the transfer
    % matrix G such that
    %   H = G*H0*G'
    arguments
        H   (:,:)
        H0  (:,:)
        k   (1,1) = size(H,1)
    end
    assert(isequal(size(H), size(H0)), 'H and H0 must be the same size')
    assert(size(H,1) == size(H,2), 'H must be square');

    %% enforce hermitian symmetry to machine precision
    H       = 1/2*(H+H');
    H0      = 1/2*(H0+H0');

    %% solve
    %J       = sqrtm(H);
    %J0      = sqrtm(H0);
    %G       = J * pinv(J0); % avoids indefinite solution
    
    %% find eigenvalue decomposition
    [Q, D]  = eigs(H, k, 'largestreal');
    [Q0,D0] = eigs(H0, k, 'largestreal');
    % take positive eigenvalues only
    D       = max(real(D), 0);
    D0      = max(real(D0),0);

    %% solve for transfer matrix G
    J       = Q * sqrt(D);
    J0      = Q0* sqrt(D0);
    G       = J * pinv(J0); % avoids indefinite solution
end
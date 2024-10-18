function H = lsqchc(C, Y, Hnull, PSD)
    % H = lsqchc(C, y, Hnull, PSD)
    %
    % estimate the N x N hermitian matrix H by minimising sum-of-squares
    % residual (Frobenius norm) of
    %   |C*H*C - Y|
    % subject to the linear equality constraint that
    %   H * Hnull(:, p) = 0                 Hnull is N x P, p = 1 .. P
    % i.e. that Hnull are null vectors of H
    % 
    % optionally, ensure that the solution H is a positive semi-definite
    % matrix
    %
    % Input:
    %   C           N x N       normal matrix (real)
    %   y           N^2 x 1     observation vector (complex)
    %   Hnull       N x P       null vector constraints (complex)
    %   PSD         logical     flag indicating if H should be positive semi-definite 
    % Output:
    %   H           N x N       estimated hermitian matrix
    arguments
        C           (:,:)       double {mustBeReal}
        Y           (:,:)       double
        Hnull       (:,:)       double = []
        PSD         (1,1)       logical = false
    end
    N           = size(C,1);
    assert(size(C,2) == N, 'normal matrix must be square');
    assert(size(Y,1) == N && size(Y,2) == N, 'observation matrix Y must be %d x %d', N);
    assert(size(Hnull,1)==N, 'null vector matrix must be %d x P', N);

    %% solve subject to linear constraints
    Q           = null(full(Hnull'))';
    Ctilde      = Q * C';
    [U,S,V]     = svd(Ctilde, 'econ');
    Ytilde      = V' * Y * V;
    Z           = S \ (Ytilde / S);
    if PSD
        % enforce Z to be positive definite results in positive
        % semidefinite solution also
        [Phi,lam]=eig(Z);
        lam     = max(0, real(diag(lam)));
        Z       = Phi * diag(lam) * Phi';
    end
    Htilde      = U * Z * U';
    H           = Q' * Htilde * Q;
end

function H = lsqhermetianSPD(C, y, Hnull)
    % H = lsqhermetianpd(C, y, Hnull)
    %
    % estimate the N x N hermetian matrix H by minimising sum-of-squares
    % residual
    %   |C*H(:) - y|
    % subject to the linear equality constraint that
    %   H * Hnull(:, p) = 0                 Hnull is N x P, p = 1 .. P
    % i.e. that Hnull are null vectors of H
    % and condition that H is positive semi-definite
    %   z' * H * z >= 0
    % for all complex z on C^N
    %
    % Input:
    %   C           N x N       normal matrix (real)
    %   y           N^2 x 1     observation vector (complex)
    %   Hnull       N x P       null vector constraints (complex)
    % Output:
    %   H           N x N       estimated Hermetian matrix
    arguments
        C           (:,:)       double {mustBeReal}
        y           (:,1)       double
        Hnull       (:,:)       double = []
    end
    N           = sqrt(size(C,1));
    assert(mod(N,1)==0, 'normal matrix must be N^2 x N^2, where N is an integer');
    assert(size(C,2) == N^2, 'normal matrix must be square');
    assert(size(y,1) == N^2, 'observation vector y must be %d x 1', N^2);
    assert(size(Hnull,1)==N, 'null vector matrix must be %d x P', N);
    P           = size(Hnull, 2);

    %% ensure Hermetian symmetry of y
    Y           = reshape(y, [N N]);
    fprintf('hermetian symmetry error in y: %g\n', norm(Y-Y','fro'));
    Y           = 1/2*(Y+Y');
    y           = Y(:);

    %% first guess: find least squares solution
    H0          = reshape(C \ y, [N N]);

    %% constrain first guess to lie orthogonal to null space
    Hspan       = null(Hnull');
    rankH       = size(Hspan, 2);
    % project onto rankH x rankH subspace
    H1          = Hspan' * H0 * Hspan;
    Qproj       = Hspan*Hspan';

    %% constrain first guess to be positive definite
    [Phi,lambdaH1]=eig(H1);
    lambdaH1    = real(diag(lambdaH1));
    lambdaH2    = max(lambdaH1, 0);
    %lambdaH2    = lambdaH2 * max(0, sum(lambdaH1)) / sum(lambdaH2);
    H2          = Phi * diag(lambdaH2) * Phi';
    % ensure diagonal is real
    H2          = 1/2*(H2+H2');
    H2full      = Hspan * H2 * Hspan';

    H=H2full;
    return;
    
    %% cholesky decomposition of initial guess
    bSPD        = 1;
    while bSPD
        [L2,bSPD]= chol(H2);
        H2      = H2 - min(real(eig(H2))) * eye(rankH);
    end
    L2vec       = chol2vec(L2);

    %% define objective function 
    function F = objective(Lvec)
        L           = vec2chol(Lvec, rankH);   % get Cholesky factor from objective
        % project up to higher dimension
        Hfull       = (Hspan * L') * L * Hspan';
        % evaluate residual
        F           = C*Hfull(:) - y;
        F           = [real(F); imag(F)];
    end

    %% minimise objective function with lsqnonlin
    % solve minimisation problem
    opts    = optimoptions('lsqnonlin', 'Display', 'iter');
    L3vec   = lsqnonlin(@objective, L2vec, [], [], opts); 
    L3      = vec2chol(L3vec, rankH);
    % constrained 
    H       = (Hspan * L3') * L3 * Hspan';
end



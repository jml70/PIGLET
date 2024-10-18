function H = lsqhermetian(C, y, Hnull, PSD)
    % H = lsqhermetian(C, y, Hnull, Hpos)
    %
    % estimate the N x N hermetian matrix H by minimising sum-of-squares
    % residual
    %   |C*H(:) - y|
    % subject to the linear equality constraint that
    %   H * Hnull(:, p) = 0                 Hnull is N x P, p = 1 .. P
    % i.e. that Hnull are null vectors of H
    % and the positive definite constraint that
    %       z' * H * z >= 0
    % for all complex-valued vectors z on C^N
    %
    % Input:
    %   C           N x N       normal matrix (real)
    %   y           N^2 x 1     observation vector (complex)
    %   Hnull       N x P       null vector constraints (complex)
    %   PSD         logical     flag indicating if H should be positive semi-definite 
    % Output:
    %   H           N x N       estimated Hermetian matrix
    arguments
        C           (:,:)       double {mustBeReal}
        y           (:,1)       double
        Hnull       (:,:)       double = []
        PSD         (1,1)       logical = false
    end
    N           = sqrt(size(C,1));
    assert(mod(N,1)==0, 'normal matrix must be N^2 x N^2, where N is an integer');
    assert(size(C,2) == N^2, 'normal matrix must be square');
    assert(size(y,1) == N^2, 'observation vector y must be %d x 1', N^2);
    assert(size(Hnull,1)==N, 'null vector matrix must be %d x P', N);
    P           = size(Hnull, 2);

    %% define orthonormal basis for Hermetian matrix
    % define the N^2 x N^2 matrix R such that
    %   H(:) = R * x
    % where x is a N^2 x 1 real vector. this maps the estimation of a
    % complex vector H(:) with symmetry constraints onto the estimation of
    % a real vector x(:) with no constraints
    index       = reshape(1:N^2, [N N]);
    trans       = index.';
    % H = (X+X')/2 + 1i*(X-X')/2
    % H(:) = R*X(:)
    %     ii          = [index(:); index(:); index(:); index(:); index(:)];
    %     jj          = [index(:); trans(:); index(:); trans(:); index(:)];
    %     offdiag     = index(:) ~= trans(:);
    %     ondiag      = index(:) == trans(:);
    %     s           = [offdiag; +offdiag; 1i*offdiag; -1i*offdiag; ondiag*2]/2;

    is_triu     = triu(index, 1) == index;
    is_tril     = tril(index,-1) == index;
    is_diag     = index == trans;                                       
    ii          = [index(:); trans(:); index(:)];
    jj          = [index(:); index(:); index(:)];
    s           = [is_triu(:)-1i*is_tril(:); is_triu(:)+1i*is_tril(:); is_diag(:)*sqrt(2)]/sqrt(2);
    R           = sparse(ii, jj, s, N^2, N^2);
    % check: R is orthonormal matrix
    %assert(isequal(R*R', speye(N^2)), 'expected R to be orthonormal');

    %% test definition of operator
    h           = randn(N^2,1);
    H           = reshape(R*h, [N N]);
    h           = R'*H(:);%R\H(:);
    fprintf('   hermetian symmetry error in operator: %g\n' ,norm(H - H'));
    fprintf('   error in inverse operator: %g\n', norm(h-h))

    %% project problem onto unconstrained basis
    RCR         = R' * (C*R);    % RinvCR = R^-1 * C * R = R' * C * R
    RinvY       = R' * y;        % RinvY  = R^-1 * y     = R' * y
    fprintf('   hermetian symmetry error in y: %g\n', norm(imag(RinvY)) / norm(RinvY));
    RinvY       = real(RinvY);  % ensure input satisfies Hermetian symmetry
    RCR         = real(RCR);    % matrix should be real

    %% test: does unconstrained solution match Hermetian solution?
%     H           = reshape(C\y, [N N]);
%     h           = real(RCR\RinvY);
%     H           = reshape(R * h, [N N]);
%     fprintf('   |H-H0| = %g\n', norm(H-H,'fro'))

    %% formulate the null vector constraint
    % the null vector constraint can be written
    %   reshape(R * h, [N N]) * Hnull(:,p) = 0
    % for each p = 1 .. P
    % here, we formulate a linear constraint such that
    %   Anull * h = 0
    % where Anull is a 2*N*P x N^2 matrix
    rankHnull   = rank(full(Hnull));
    assert(P == rankHnull, 'expected %d linear independent constraints for %d x %d Hnull', rankHnull, N, P);
    Hspan       = null(full(Hnull')); % span of H is orthogonal to null space
    rankH       = size(Hspan,2);
    assert(rankH + rankHnull == N, 'expected rank(Hnull) + rank(Hspan) = N');
    Anull_pq    = cell(P, rankH);
    Anull_pp    = cell(P, P);
    
    for p = 1 : P
        %% define linear constraint
        % the following defines a linear operator Ap where
        %   Ap * h(:) = H*Hnull(:,p)
        for q = 1 : rankH
            ep_eq   = Hnull(:,p) * Hspan(:,q)';
            Apq     = ep_eq(:)' * R;
            Anull_pq{p,q} = [real(Apq); imag(Apq)];
        end
        for q = 1 : p
            ep_eq   = Hnull(:,p) * Hnull(:,q)';
            Apq     = ep_eq(:)' * R;
            if p == q
                Anull_pp{p,q} = real(Apq);
            else
                Anull_pp{p,q}= [real(Apq); imag(Apq)];
            end
        end
    end
    % concatenate constraint matrices together
    Anull       = cell2mat([Anull_pq(:); Anull_pp(:)]); 
    % check:
    expectedRank= N^2-(N-rankHnull)^2;
    bnull       = zeros(size(Anull,1),1);
    assert(size(Anull,1) == expectedRank, 'constraint matrix has size %d x %d, expected %d x %d', size(Anull), expectedRank, N^2);
    %rankA       = rank(full(Anull));
    %assert(rankA == expectedRank, 'constraint matrix has rank %d, expected %d\n', rankA, expectedRank);

    %% solve system with linear constraints
    fprintf('   solving system with linear constraints\n');
    if PSD
        ipos    = find(eye(N));
        Apos    = -R(ipos,:);
        bpos    = zeros(N,1);
        opts    = optimoptions('lsqlin', 'Display', 'off');
        h       = lsqlin(RCR, RinvY, Apos, bpos, Anull, bnull, [], [], [], opts);
    else
        opts    = optimoptions('lsqlin', 'Display', 'off');
        h       = lsqlin(RCR, RinvY, [], [], Anull, bnull, [], [], [], opts);
    end
    H           = reshape(R * h, [N N]);
    % check solution
    fprintf('      |H-H''|=%g\n', norm(H-H','fro'));
    fprintf('      |H*Hnull| = %g\n', norm(H*Hnull,'fro'));
    fprintf('      |H| = %g\n', norm(H,'fro'));

    if ~PSD
        return;
    end

    %% iteratively add further positive definite constraints
    % H should be a positive definite Hermetian matrix, meaning
    %   z_i* H_ij z_j >= 0
    % for all complex vectors z on C^N
    % 
    % here, we formulate the positive definite constraint for a limited set
    % of vectors z, corresponding to the eigenvectors of our latest estimate
    n_iter_max      = 100;
    for iter = 1 : n_iter_max
        %% find eigenvalues
        [Phi,lambda]= eig(H);
        lambda=diag(lambda);
        fprintf('iter=%d, min(eig) = %g, max(eig) = %g, N(eig>0) = %d\n', iter, min(lambda), max(lambda), nnz(lambda>0));
        if min(lambda) > 0
            % solution has converged
            return;
        end
        %% add to constraint
        Apos_new    = sparse(N, N^2);
        bpos_new    = zeros(N, 1);
        for n = 1 : N
            z       = Phi(:, n);
            zizj    = z * z';
            % positive definite constraint is
            % zizj(:)' * R * h >= 0
            Apos_new(n,:)= -zizj(:)' * R;
        end
        Apos        = [Apos; Apos_new];
        bpos        = [bpos; bpos_new];

        %% solve system with updated constraint
        opts        = optimoptions('lsqlin', 'Display', 'iter', 'Algorithm', 'active-set');% active set allows initial guess
        h           = lsqlin(RCR, RinvY, Apos, bpos, Anull, bnull, [], [], h, opts);
        H           = reshape(R * h, [N N]);
        % check solution
        fprintf('      |H-H''|=%g\n', norm(H-H','fro'));
        fprintf('      |H*Hnull| = %g\n', norm(H*Hnull,'fro'));
        fprintf('      |H| = %g\n', norm(H,'fro'));
    end
end

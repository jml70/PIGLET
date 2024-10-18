function T = nearisotoeplitz(S, A, b)
    % construct an isotropic toeplitz matrix
    %   T = blkdiag(toeplitz(t(:,1)), toeplitz(t(:,2))
    % which is nearest in the Frobenius norm sense to S
    % subject to the equality constraint
    %   A*t(:) = b

    assert(mod(size(S,1),2) == 0, 'expected N to be even');
    N   = size(S,1)/2;
    assert(size(S,2) == 2*N, 'expected S to be square');
    assert(size(A,2) == 2*N, 'expected size(A,2) == size(S,1)');

    %% construct basis
    C   = cell(1,N);
    for i = 1 : N
        % toeplitz basis matrix
        g   = sparse(i,1,1,N,1);
        G   = toeplitz(g);
        C{i}= G(:);
    end
    C   = cell2mat(C);
    C   = blkdiag(C,C);

    %% solve for optimal toeplitz matrix satisfying equality constraint
    S11 = S(1:N, 1:N);
    S22 = S(N+1:end,N+1:end);
    %opts= optimoptions('lsqlin', 'Display','off');
    %t   = lsqlin(C, [S11(:); S22(:)], [], [], A, b, [], [], [], opts);
    CtC = C'*C;
    CtY = C'*[S11(:); S22(:)];
    t   = lsqlineq(CtC, CtY, A, b);
    t   = reshape(t,[],2);
    T   = isotoeplitz(t);
end